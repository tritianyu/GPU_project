#pragma once

#include <cuda_runtime.h>
#include "sparse.hpp"

namespace pf {
struct GpuIlu;

// Upload the fixed structure from Ilu::symbolic once. The caller owns the
// stream and passes device pointers for all matrix values and vectors.
GpuIlu* new_ilu(const Ilu& a, cudaStream_t s);
void drop_ilu(GpuIlu* a);
void factor_ilu(GpuIlu* a, const double* deviceJvalues);
void apply_ilu(GpuIlu* a, const double* input, double* output);
} // namespace pf
