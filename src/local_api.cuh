#pragma once
#include <cuda_runtime.h>
#include "tile.hpp"
namespace pf {
struct LocalData {
 const Tile *tiles; // indexed by global bus index
 const int *rows; // sorted equation indices per task
 const Entry *entries;
 const int *slots; // q*d indices into Z in column major
 const double *J;
 const int *extra; // indices of additional variables
 const int *cptr, *crow, *cpos; // CSC pointer,row,offset into J
 double *Z,*loss,*gain,*trial; // loss=ell1, gain=ell1-ell2, trial=g (null without selection)
 int *bad; // per bus flag. Zeroed before launch, set 1 if rank/nonfinite
 double *residual; // allocated only for split screen
};
// mode=0 no screen, 1 fused, 2 store residual, with launch_screen later
void launch_fit(LocalData a, const int* ids, int count, int P, int Qb, int mode, cudaStream_t stream);
void launch_screen(LocalData a, int nbus, cudaStream_t stream);
// rowIds maps task index to row index, g is power of 2 in 1..32
void launch_rows(const int* ptr,const int* col,const double* val,const double* x,double* y,
                 const int* rowIds,int count,int g,cudaStream_t stream);
}
