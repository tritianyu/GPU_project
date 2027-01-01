#include "local_api.cuh"

#include <math.h>
#include <stdexcept>

namespace pf {
namespace {

constexpr unsigned full_mask = 0xffffffffu;
constexpr double rank_tol = 1.e-12;

// A task owns one complete warp (P=32) or a complete block (P=64).
// Only the latter has inter-warp communication. Every lane, including
// padding rows and the unused half of an odd column pair, visits the
// same reductions and barriers as all the other lanes in its task.
template<int P>
__device__ __forceinline__ void barrier() {
    if constexpr (P == 32) __syncwarp(full_mask);
    else __syncthreads();
}

__device__ __forceinline__ double warp_sum(double x) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_xor_sync(full_mask, x, delta);
    return x;
}

// Return the same sum to every lane in the reduction. For P=64,
// Whole=false produces two independent sums, one for each column.
template<int P, bool Whole>
__device__ __forceinline__ double sum(double x, double* partial) {
    x = warp_sum(x);
    if constexpr (P == 32) {
        return x;
    } else {
        const int tid = threadIdx.x;
        if ((tid & 31) == 0) partial[tid / 32] = x;
        __syncthreads();
        if constexpr (Whole) {
            x = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        } else {
            const int k = (tid / 64) * 2;
            x = partial[k] + partial[k + 1];
        }
        __syncthreads();  // all consumers done before scratch reuse
        return x;
    }
}

template<int P, int Q>
struct Workspace {
    // Column-major [A | D]. Upper triangle holds R, strict lower
    // triangle stores the Householder vectors with implicit leading 1.
    double panel[P * (Q + 2)];
    double tau[Q];
    double partial[12];
    int row[P];
};

// Apply reflector k to [first,end). Groups without a valid column
// still reduce zeros to keep the 128-thread barrier schedule uniform.
template<int P, int Q>
__device__ void reflect(Workspace<P,Q>& w, int tid, int p, int k,
                        int first, int end) {
    constexpr int groups = P / 32;
    const int group = tid / P, r = tid % P;
    const bool active = r >= k && r < p;
    const double v = !active ? 0.0 : (r == k ? 1.0 : w.panel[k*P+r]);
    const double tau = w.tau[k];
    for (int base = first; base < end; base += groups) {
        const int j = base + group;
        const bool update = active && j < end;
        const double a = update ? w.panel[j*P+r] : 0.0;
        const double dot = sum<P,false>(v*a, w.partial);
        if (update) w.panel[j*P+r] = fma(-tau*dot, v, a);
    }
    barrier<P>();
}

// The residual is zero outside the original row list. A candidate may
// touch new rows, which still count towards the norm in the denominator.
__device__ int find_row(const int* rows, int n, int global_row) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (rows[mid] < global_row) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && rows[lo] == global_row ? lo : -1;
}

// One warp per candidate column, cycling when there are more candidates
// than warps. Using the same warp reduction order in both paths keeps
// the fused and split scores comparable.
template<int P>
__device__ void screen(LocalData a, int bus, Tile t, int tid,
                       const double* residual, int* rows, double* partial) {
    constexpr int threads = P == 32 ? 32 : 128;
    constexpr int warps = threads / 32;
    const int warp = tid / 32, lane = tid % 32;
    if (tid < t.p) rows[tid] = a.rows[t.row + tid];
    barrier<P>();

    double best0 = 0.0, best1 = 0.0;
    bool bad = false;
    for (int j = warp; j < t.count; j += warps) {
        const int c = a.extra[t.extra + j];
        double norm2 = 0.0, dot0 = 0.0, dot1 = 0.0;
        for (int k = a.cptr[c] + lane; k < a.cptr[c+1]; k += 32) {
            const double b = a.J[a.cpos[k]];
            norm2 = fma(b, b, norm2);
            const int r = find_row(rows, t.p, a.crow[k]);
            if (r >= 0) {
                dot0 = fma(b, residual[r], dot0);
                if (t.d == 2) dot1 = fma(b, residual[P+r], dot1);
            }
        }
        norm2 = warp_sum(norm2);
        dot0 = warp_sum(dot0);
        if (t.d == 2) dot1 = warp_sum(dot1);
        if (!(norm2 > 0) || !isfinite(norm2)) {
            bad = true;
            continue;
        }
        const double g0 = dot0*dot0/norm2, g1 = dot1*dot1/norm2;
        bad |= !isfinite(g0) || !isfinite(g1);
        best0 = fmax(best0, g0);
        best1 = fmax(best1, g1);
    }
    if (lane == 0) {
        partial[warp] = best0;
        partial[warps + warp] = best1;
        partial[2*warps + warp] = bad ? 1.0 : 0.0;
    }
    barrier<P>();
    if (tid == 0) {
        for (int j = 1; j < warps; ++j) {
            best0 = fmax(best0, partial[j]);
            best1 = fmax(best1, partial[warps+j]);
            bad |= partial[2*warps+j] != 0.0;
        }
        if (bad || !isfinite(best0+best1)) a.bad[bus] = 1;
        else a.trial[bus] = best0 + best1;
    }
}

template<int P, int Q>
__global__ void fit_kernel(LocalData a, const int* ids, int count, int mode) {
    constexpr int per_block = P == 32 ? 2 : 1;
    constexpr int threads = P == 32 ? 32 : 128;
    constexpr int groups = threads / P;
    __shared__ Workspace<P,Q> tiles[per_block];
    const int local = threadIdx.x / threads, tid = threadIdx.x % threads;
    const int item = blockIdx.x * per_block + local;
    if (item >= count) return;  // entire task, never part of a task

    const int bus = ids[item];
    const Tile t = a.tiles[bus];
    if (tid == 0) {
        a.loss[bus] = a.gain[bus] = 0.0;
        if (a.trial) a.trial[bus] = 0.0;
    }
    if (t.p < t.q || t.p > P || t.q < 1 || t.q > Q ||
        t.q1 < 1 || t.q1 > t.q || t.d < 1 || t.d > 2 ||
        t.target0 < 0 || t.target0 >= t.p ||
        (t.d == 2 && (t.target1 < 0 || t.target1 >= t.p))) {
        if (tid == 0) a.bad[bus] = 1;
        return;
    }

    Workspace<P,Q>& w = tiles[local];
    double* rhs = w.panel + P*t.q;
    for (int i = tid; i < P*(t.q+t.d); i += threads) w.panel[i] = 0.0;
    barrier<P>();

    double f2 = 0.0;
    for (int i = tid; i < t.ngather; i += threads) {
        const Entry e = a.entries[t.gather + i];
        const double value = a.J[e.csr];
        w.panel[P*e.col + e.row] = value;
        f2 = fma(value, value, f2);
    }
    if (tid == 0) {
        rhs[t.target0] = 1.0;
        if (t.d == 2) rhs[P + t.target1] = 1.0;
    }
    const double frob = sqrt(sum<P,true>(f2, w.partial));
    barrier<P>();
    if (!isfinite(frob) || frob == 0.0) {
        if (tid == 0) a.bad[bus] = 1;
        return;
    }

    // Only the first group constructs v. All lanes acquire the original
    // pivot before the reduction barrier, so overwriting it is safe.
    for (int k = 0; k < t.q; ++k) {
        const bool active = tid >= k && tid < t.p;
        const double x = active ? w.panel[P*k + tid] : 0.0;
        const double pivot = w.panel[P*k + k];
        barrier<P>();
        const double norm = sqrt(sum<P,true>(x*x, w.partial));
        if (!isfinite(norm) || norm <= rank_tol * frob) {
            if (tid == 0) a.bad[bus] = 1;
            return;
        }
        const double beta = -copysign(norm, pivot);
        if (tid == k) {
            w.panel[P*k + k] = beta;
            w.tau[k] = (beta-pivot)/beta;
        } else if (active) {
            w.panel[P*k + tid] = x/(pivot-beta);
        }
        barrier<P>();
        reflect(w, tid, t.p, k, k+1, t.q+t.d);
    }

    // Orthogonal tails are measured before back substitution changes H1.
    double added = 0.0, tail = 0.0;
    for (int i = tid; i < t.p*t.d; i += threads) {
        const int r = i%t.p, c = i/t.p;
        const double h = rhs[P*c + r];
        if (r >= t.q) tail = fma(h, h, tail);
        else if (r >= t.q1) added = fma(h, h, added);
    }
    const double gain = sum<P,true>(added, w.partial);
    const double loss = gain + sum<P,true>(tail, w.partial);
    barrier<P>();
    if (!isfinite(loss)) {
        if (tid == 0) a.bad[bus] = 1;
        return;
    }
    if (tid == 0) {
        a.loss[bus] = loss;
        a.gain[bus] = gain;
    }

    const int col = tid % P, group = tid / P;
    for (int k = t.q-1; k >= 0; --k) {
        for (int base = 0; base < t.d; base += groups) {
            const int c = base + group;
            const double v = c < t.d && col > k && col < t.q
                             ? w.panel[P*col+k]*rhs[P*c+col] : 0.0;
            const double dot = sum<P,false>(v, w.partial);
            if (col == 0 && c < t.d)
                rhs[P*c+k] = (rhs[P*c+k]-dot)/w.panel[P*k+k];
        }
        barrier<P>();
    }

    const bool test = mode != 0 && t.count > 0 && t.q1 == t.q;
    bool bad = false;
    for (int i = tid; i < t.q*t.d; i += threads) {
        const int pos = P*(i/t.q) + i%t.q;
        bad |= !isfinite(rhs[pos]);
        a.Z[a.slots[t.slot+i]] = rhs[pos];
        if (test) rhs[pos] = 0.0;
    }
    if (sum<P,true>(bad ? 1.0 : 0.0, w.partial) != 0.0) {
        if (tid == 0) a.bad[bus] = 1;
        return;
    }
    if (!test) return;
    barrier<P>();

    // Apply Q to [0; H2] in reverse reflector order. The recovered
    // residual uses original equation coordinates, not QR coordinates.
    for (int k = t.q-1; k >= 0; --k)
        reflect(w, tid, t.p, k, t.q, t.q+t.d);
    if (mode == 1) {
        screen<P>(a, bus, t, tid, rhs, w.row, w.partial);
    } else {
        for (int i = tid; i < t.p*t.d; i += threads)
            a.residual[t.residual+i] = rhs[P*(i/t.p) + i%t.p];
    }
}

__global__ void screen_kernel(LocalData a, int nbus) {
    const int bus = blockIdx.x;
    if (bus >= nbus) return;
    const Tile t = a.tiles[bus];
    if (t.count <= 0 || t.q != t.q1 || t.p > 64 || t.q > 32 || a.bad[bus]) return;
    __shared__ double residual[2*64], partial[12];
    __shared__ int rows[64];
    const int tid = threadIdx.x;
    if (tid < t.p*t.d)
        residual[64*(tid/t.p) + tid%t.p] = a.residual[t.residual+tid];
    // screen() starts with a block barrier after staging its row list.
    screen<64>(a, bus, t, tid, residual, rows, partial);
}

// One subwarp per output row. Every lane executes the shuffle, even
// in the last (partially populated) warp, with zero padding for empty rows.
template<int G>
__global__ void rows_kernel(const int* ptr, const int* col, const double* val,
                            const double* x, double* y, const int* rows, int count) {
    const int i = blockIdx.x*(blockDim.x/G) + threadIdx.x/G;
    const int lane = threadIdx.x % G;
    const bool valid = i < count;
    const int r = valid ? (rows ? rows[i] : i) : 0;
    double v = 0.0;
    if (valid) {
        for (int k = ptr[r] + lane; k < ptr[r+1]; k += G)
            v = fma(val[k], x[col[k]], v);
    }
    #pragma unroll
    for (int delta = G/2; delta > 0; delta /= 2)
        v += __shfl_down_sync(full_mask, v, delta, G);
    if (valid && lane == 0) y[r] = v;
}

template<int P, int Q>
void dispatch_fit(LocalData a, const int* ids, int count, int mode, cudaStream_t stream) {
    constexpr int per_block = P == 32 ? 2 : 1;
    constexpr int threads = P == 32 ? 64 : 128;
    fit_kernel<P,Q><<<1+(count-1)/per_block, threads, 0, stream>>>(a, ids, count, mode);
}

template<int P>
void dispatch_width(LocalData a, const int* ids, int count, int q, int mode, cudaStream_t stream) {
    switch (q) {
        case 8:  return dispatch_fit<P,8>(a, ids, count, mode, stream);
        case 16: return dispatch_fit<P,16>(a, ids, count, mode, stream);
        case 24: return dispatch_fit<P,24>(a, ids, count, mode, stream);
        case 32: return dispatch_fit<P,32>(a, ids, count, mode, stream);
        default: throw std::invalid_argument("QR column capacity must be 8, 16, 24 or 32");
    }
}

template<int G>
void dispatch_rows(const int* ptr, const int* col, const double* val, const double* x,
                   double* y, const int* ids, int count, cudaStream_t stream) {
    constexpr int threads = 128;
    rows_kernel<G><<<1+(count-1)/(threads/G), threads, 0, stream>>>(
        ptr, col, val, x, y, ids, count);
}

} // namespace

void launch_fit(LocalData a, const int* ids, int count, int P, int Qb, int mode,
                cudaStream_t stream) {
    if (count <= 0) return;
    if (mode < 0 || mode > 2) throw std::invalid_argument("invalid screening mode");
    if (P == 32) return dispatch_width<32>(a, ids, count, Qb, mode, stream);
    if (P == 64) return dispatch_width<64>(a, ids, count, Qb, mode, stream);
    throw std::invalid_argument("QR row capacity must be 32 or 64");
}

void launch_screen(LocalData a, int nbus, cudaStream_t stream) {
    if (nbus > 0) screen_kernel<<<nbus, 128, 0, stream>>>(a, nbus);
}

void launch_rows(const int* ptr, const int* col, const double* val, const double* x,
                 double* y, const int* rowIds, int count, int g, cudaStream_t stream) {
    if (count <= 0) return;
    switch (g) {
        case 1:  return dispatch_rows<1>(ptr, col, val, x, y, rowIds, count, stream);
        case 2:  return dispatch_rows<2>(ptr, col, val, x, y, rowIds, count, stream);
        case 4:  return dispatch_rows<4>(ptr, col, val, x, y, rowIds, count, stream);
        case 8:  return dispatch_rows<8>(ptr, col, val, x, y, rowIds, count, stream);
        case 16: return dispatch_rows<16>(ptr, col, val, x, y, rowIds, count, stream);
        case 32: return dispatch_rows<32>(ptr, col, val, x, y, rowIds, count, stream);
        default: throw std::invalid_argument("row lanes must be powers of two up to 32");
    }
}

} // namespace pf
