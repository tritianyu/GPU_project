#include "select.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <math.h>

namespace pf {
namespace {

void check(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string("SPAI selection: ") + cudaGetErrorString(code));
}

enum class Score { Gain, Loss, Cost, Mapped };

struct Cost {
    Count w, n;
};
struct Combine {
    __host__ __device__ Cost operator()(Cost a, Cost b) const {
        return {a.w+b.w, a.n+b.n};
    }
};
struct Candidate {
    Cost cost;            // zero for an ineligible expansion
    double mapped;
    int first, count;     // one tile per bus, or two for separate PQ
};
struct Result {
    Cost used;
    double lambda, mu;
    int invalid;
};

__global__ void score_buses(int n, const Candidate* candidates, Score method,
                            const double* loss, const double* trial,
                            double* score, int* ids, Result* result) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    const Candidate a = candidates[b];
    ids[b] = b;
    score[b] = 0.0;
    if (a.cost.w == 0) return;
    const double* values = method == Score::Loss ? loss : trial;
    double v = values[a.first];
    if (a.count == 2) v += values[a.first+1];
    const double denom = method == Score::Mapped ? a.mapped : double(a.cost.w);
    if (!isfinite(v) || !(denom > 0) || !isfinite(denom)) {
        atomicExch(&result->invalid, 1);
        return;
    }
    if (v <= 0.0) return;
    const double key = (method == Score::Cost ? 1.0 : v) / denom;
    if (isfinite(key)) score[b] = key;
    else atomicExch(&result->invalid, 1);
}

// Keeping the zero-score suffix avoids a host round trip for a compacted
// count. Its entries contribute zero to both components of the scan.
__global__ void gather_costs(int n, const Candidate* candidates, const double* score,
                             const int* ids, Cost* costs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        costs[i] = score[i] > 0.0 ? candidates[ids[i]].cost : Cost{0,0};
}

__device__ bool fits(Cost x, Cost budget) {
    return x.w <= budget.w && x.n <= budget.n;
}

__global__ void mark_prefix(int n, const Candidate* candidates, Cost budget,
                            const double* score, const int* ids, const Cost* prefix,
                            const double* trial, int* mask, Result* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int b = ids[i];
    const Cost here = prefix[i];
    const bool admitted = fits(here, budget);
    mask[b] = admitted && score[i] > 0.0;

    // Nonnegative increments imply one crossing at most. Only that lane
    // or the last lane of a fully feasible list writes the totals.
    if (admitted) {
        if (i == n-1) result->used = here;
        return;
    }
    const Cost prev = i == 0 ? Cost{0,0} : prefix[i-1];
    if (!fits(prev, budget)) return;
    result->used = prev;
    const Candidate a = candidates[b];
    double g = trial[a.first];
    if (a.count == 2) g += trial[a.first+1];
    if (!isfinite(g)) atomicExch(&result->invalid, 1);
    result->lambda = g / double(a.cost.w);
    result->mu = g / double(a.cost.n);
}

template<class T>
void device_alloc(T*& ptr, size_t count) {
    check(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * count));
}

template<class T>
void pinned_alloc(T*& ptr, size_t count) {
    check(cudaMallocHost(reinterpret_cast<void**>(&ptr), sizeof(T) * count));
}

} // namespace

struct DeviceSelector {
    cudaStream_t stream{};
    int n = 0;
    Score method{};
    Cost budget{};
    bool pending = false;
    Candidate *candidates = nullptr, *host_candidates = nullptr;
    double *keys = nullptr, *sorted = nullptr;
    int *ids = nullptr, *order = nullptr, *mask = nullptr, *host_mask = nullptr;
    Cost *costs = nullptr, *prefix = nullptr;
    Result *result = nullptr, *host_result = nullptr;
    void* temp = nullptr;
    size_t bytes = 0;

    ~DeviceSelector() {
        // cudaFree also orders outstanding uses on an exceptional exit.
        cudaFree(temp);
        cudaFree(candidates);
        cudaFree(keys);
        cudaFree(sorted);
        cudaFree(ids);
        cudaFree(order);
        cudaFree(costs);
        cudaFree(prefix);
        cudaFree(mask);
        cudaFree(result);
        if (host_candidates) cudaFreeHost(host_candidates);
        if (host_mask) cudaFreeHost(host_mask);
        if (host_result) cudaFreeHost(host_result);
    }

    void sort(size_t& space) {
        // CUB's stable sort preserves the input bus index for equal FP64 keys.
        check(cub::DeviceRadixSort::SortPairsDescending(
            temp, space, keys, sorted, ids, order, n, 0, 64, stream));
    }
    void scan(size_t& space) {
        check(cub::DeviceScan::InclusiveScan(
            temp, space, costs, prefix, Combine{}, n, stream));
    }
};

DeviceSelector* new_selector(const Pattern& f, const Options& o, cudaStream_t stream) {
    require(o.selects() && o.method != "oracle", "unsupported GPU selection method");
    const int n = f.nbus;
    require(n > 0 && size_t(n) == f.info.size(), "invalid SPAI selection dimensions");
    auto s = std::make_unique<DeviceSelector>();
    s->stream = stream;
    s->n = n;
    s->budget = {f.bw, f.bn};
    s->method = o.method == "cost" ? Score::Cost : o.method == "loss" ? Score::Loss :
                o.method == "mapped" ? Score::Mapped : Score::Gain;

    device_alloc(s->candidates,n);
    device_alloc(s->keys,n);
    device_alloc(s->sorted,n);
    device_alloc(s->ids,n);
    device_alloc(s->order,n);
    device_alloc(s->costs,n);
    device_alloc(s->prefix,n);
    device_alloc(s->mask,n);
    device_alloc(s->result,1);
    pinned_alloc(s->host_candidates,n);
    pinned_alloc(s->host_mask,n);
    pinned_alloc(s->host_result,1);
    size_t sort_bytes = 0, scan_bytes = 0;
    s->sort(sort_bytes);
    s->scan(scan_bytes);
    s->bytes = std::max(size_t(1), std::max(sort_bytes,scan_bytes));
    check(cudaMalloc(&s->temp, s->bytes));

    int first = 0;
    for (int b = 0; b < n; ++b) {
        const auto& m = f.info[b];
        const int count = o.separatePQ ? m.d : 1;
        const Cost cost = m.eligible ? Cost{m.w,m.n} : Cost{0,0};
        s->host_candidates[b] = {cost, m.mapped, first, count};
        first += count;
    }
    check(cudaMemcpyAsync(s->candidates, s->host_candidates, sizeof(Candidate)*n,
                          cudaMemcpyHostToDevice, stream));
    return s.release();
}

void drop_selector(DeviceSelector* s) { delete s; }

void start_selection(DeviceSelector* s, const double* loss, const double* trial) {
    require(s && !s->pending && loss && trial, "invalid GPU selection start");
    const int n = s->n;
    constexpr int threads = 128;
    const int blocks = 1 + (n-1)/threads;
    const cudaStream_t stream = s->stream;
    check(cudaMemsetAsync(s->result, 0, sizeof(Result), stream));
    score_buses<<<blocks,threads,0,stream>>>(n, s->candidates, s->method, loss, trial,
                                            s->keys, s->ids, s->result);
    check(cudaGetLastError());
    size_t bytes = s->bytes;
    s->sort(bytes);
    gather_costs<<<blocks,threads,0,stream>>>(n, s->candidates, s->sorted, s->order, s->costs);
    check(cudaGetLastError());
    bytes = s->bytes;
    s->scan(bytes);
    mark_prefix<<<blocks,threads,0,stream>>>(n, s->candidates, s->budget, s->sorted, s->order,
                                           s->prefix, trial, s->mask, s->result);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(s->host_mask, s->mask, sizeof(int)*n, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(s->host_result, s->result, sizeof(Result), cudaMemcpyDeviceToHost, stream));
    s->pending = true;
}

Choice finish_selection(DeviceSelector* s, const Pattern& f) {
    require(s && s->pending && f.nbus == s->n, "invalid GPU selection join");
    check(cudaStreamSynchronize(s->stream));
    s->pending = false;
    const Result& r = *s->host_result;
    require(!r.invalid, "nonfinite GPU score or invalid selection cost");
    require(r.used.w <= f.bw && r.used.n <= f.bn, "GPU selection exceeds budget");
    Choice out(f);
    std::copy_n(s->host_mask, s->n, out.mask.begin());
    out.usedW = r.used.w;
    out.usedN = r.used.n;
    out.lambda = r.lambda;
    out.mu = r.mu;
    return out;
}

} // namespace pf
