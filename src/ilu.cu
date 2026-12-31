#include "ilu.cuh"

#include <math.h>

namespace pf {
namespace {

constexpr int block_size = 128;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("GPU ILU(0): ") + cudaGetErrorString(status));
}

struct IluView {
    const int *ptr, *col, *diag, *perm, *pos, *low, *up;
    int *bad;
    double *val, *tmp;
};

// One thread owns a short row. At each pivot we intersect the two sorted
// row tails. This retains exactly the pattern of the original Jacobian
// without a dense, per-thread marker array or cross-thread writes.
__global__ void factor_rows(IluView a, const double* jac, int first, int count) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count) return;
    const int i = a.low[first + r];
    const int start = a.ptr[i], end = a.ptr[i + 1];
    for (int k = start; k < end; ++k)
        a.val[k] = jac[a.pos[k]];

    for (int k = start; k < a.diag[i]; ++k) {
        const int j = a.col[k];
        const double pivot = a.val[a.diag[j]];
        if (pivot == 0.0 || !isfinite(pivot)) {
            atomicMin(a.bad, j);
            return;
        }
        const double lij = a.val[k] / pivot;
        a.val[k] = lij;
        int t = k + 1, p = a.diag[j] + 1;
        const int limit = a.ptr[j + 1];
        while (t < end && p < limit) {
            const int it = a.col[t], jp = a.col[p];
            if (it == jp) a.val[t] -= lij * a.val[p];
            if (it <= jp) ++t;
            if (jp <= it) ++p;
        }
    }
    bool bad = a.val[a.diag[i]] == 0.0;
    for (int k = start; k < end; ++k)
        bad = bad || !isfinite(a.val[k]);
    if (bad) atomicMin(a.bad, i);
}

// L has unit diagonal. Gather P*x on its first use, then scatter P^T*z
// as each upper solve finishes. All intermediate entries stay on device.
template<bool lower>
__global__ void solve_rows(IluView a, const double* x, double* y, int first, int count) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count) return;
    const int i = (lower ? a.low : a.up)[first + r];
    const int begin = lower ? a.ptr[i] : a.diag[i] + 1;
    const int end = lower ? a.diag[i] : a.ptr[i + 1];
    double v = lower ? x[a.perm[i]] : a.tmp[i];
    for (int k = begin; k < end; ++k)
        v -= a.val[k] * a.tmp[a.col[k]];
    if constexpr (!lower) {
        v /= a.val[a.diag[i]];
        y[a.perm[i]] = v;
    }
    a.tmp[i] = v;
}

} // namespace

struct GpuIlu {
    int n = 0;
    cudaStream_t stream = nullptr;
    std::vector<int> low_ptr, up_ptr;
    int* indices = nullptr;
    double* values = nullptr;
    IluView view{};
    ~GpuIlu() {
        if (values) cudaFree(values);
        if (indices) cudaFree(indices);
    }
};

GpuIlu* new_ilu(const Ilu& a, cudaStream_t s) {
    const int n = a.lu.n;
    const auto nnz = a.lu.col.size();
    require(n > 0 && !a.low.ptr.empty() && !a.up.ptr.empty() &&
            a.low.ptr.back() == n && a.up.ptr.back() == n, "missing ILU symbolic analysis");
    auto gpu = std::make_unique<GpuIlu>();
    gpu->n = n;
    gpu->stream = s;
    gpu->low_ptr = a.low.ptr;
    gpu->up_ptr = a.up.ptr;

    // Two allocations shared by all Newton steps, including the triangular
    // solve vector and a single integer to record the first invalid row.
    const std::size_t ints = a.lu.ptr.size() + nnz + a.diag.size() + a.perm.size()
        + a.pos.size() + a.low.rows.size() + a.up.rows.size() + 1;
    check(cudaMalloc(&gpu->indices, ints * sizeof(int)));
    check(cudaMalloc(&gpu->values, (nnz + n) * sizeof(double)));
    int* cursor = gpu->indices;
    auto upload = [&](const std::vector<int>& v) {
        int* dest = cursor;
        cursor += v.size();
        check(cudaMemcpyAsync(dest, v.data(), v.size() * sizeof(int),
                              cudaMemcpyHostToDevice, s));
        return dest;
    };
    auto& d = gpu->view;
    d.ptr = upload(a.lu.ptr);
    d.col = upload(a.lu.col);
    d.diag = upload(a.diag);
    d.perm = upload(a.perm);
    d.pos = upload(a.pos);
    d.low = upload(a.low.rows);
    d.up = upload(a.up.rows);
    d.bad = cursor;
    d.val = gpu->values;
    d.tmp = d.val + nnz;
    check(cudaStreamSynchronize(s)); // the caller may now release the host maps
    return gpu.release();
}

void drop_ilu(GpuIlu* a) { delete a; }

void factor_ilu(GpuIlu* a, const double* deviceJvalues) {
    const auto s = a->stream;
    check(cudaMemcpyAsync(a->view.bad, &a->n, sizeof(int), cudaMemcpyHostToDevice, s));
    const auto& levels = a->low_ptr;
    for (std::size_t l = 1; l < levels.size(); ++l) {
        const int first = levels[l - 1], count = levels[l] - first;
        if (!count) continue;
        factor_rows<<<1 + (count - 1) / block_size, block_size, 0, s>>>(
            a->view, deviceJvalues, first, count);
        check(cudaGetLastError());
    }
    int bad;
    check(cudaMemcpyAsync(&bad, a->view.bad, sizeof(int), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    if (bad != a->n)
        throw std::runtime_error("GPU ILU(0) zero pivot or nonfinite factor at row " +
                                 std::to_string(bad));
}

void apply_ilu(GpuIlu* a, const double* input, double* output) {
    // Stream order provides a grid-wide dependency boundary between
    // levels. There is no host wait or scalar transfer in either solve.
    for (bool lower : {true, false}) {
        const auto& levels = lower ? a->low_ptr : a->up_ptr;
        for (std::size_t l = 1; l < levels.size(); ++l) {
            const int first = levels[l - 1], count = levels[l] - first;
            if (!count) continue;
            const int blocks = 1 + (count - 1) / block_size;
            if (lower)
                solve_rows<true><<<blocks, block_size, 0, a->stream>>>(
                    a->view, input, output, first, count);
            else
                solve_rows<false><<<blocks, block_size, 0, a->stream>>>(
                    a->view, input, output, first, count);
            check(cudaGetLastError());
        }
    }
}

} // namespace pf
