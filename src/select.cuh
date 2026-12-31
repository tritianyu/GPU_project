#pragma once

#include "spai.hpp"
#include <cuda_runtime.h>

namespace pf {

struct DeviceSelector;
DeviceSelector* new_selector(const Pattern& f, const Options& o, cudaStream_t stream);
void drop_selector(DeviceSelector*);

// Inputs stay live on the device until the selection stream has consumed
// them. The caller orders this stream after the initial fit/screen event.
void start_selection(DeviceSelector*, const double* loss, const double* trial);
Choice finish_selection(DeviceSelector*, const Pattern& f);

} // namespace pf
