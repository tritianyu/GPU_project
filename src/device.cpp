#include <cuda_runtime_api.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace pf {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
}

// Use the runtime's current device, respecting the job's CUDA_VISIBLE_DEVICES.
std::string gpu_info() {
    int id, runtime, driver;
    cudaDeviceProp p{};
    check(cudaGetDevice(&id));
    check(cudaGetDeviceProperties(&p,id));
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaDriverGetVersion(&driver));
    std::ostringstream s;
    s << "Device " << id << ": " << p.name << " sm_" << p.major << p.minor
      << " compute_cap=" << p.major << '.' << p.minor
      << " memory_MiB=" << p.totalGlobalMem / (1024*1024)
      << " SMs=" << p.multiProcessorCount << " warp=" << p.warpSize
      << " shared_per_block=" << p.sharedMemPerBlock
      << " runtime=" << runtime << " driver=" << driver;
    return s.str();
}
} // namespace pf

#ifdef PF_DEVICE_QUERY
int main() {
    try {
        std::cout << pf::gpu_info() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\nOn Nash, run device_query in a GPU Slurm job.\n";
        return 1;
    }
}
#endif
