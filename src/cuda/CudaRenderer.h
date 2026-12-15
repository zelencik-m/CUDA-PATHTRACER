#pragma once

// Plain C++ interface to the CUDA backend. Compiled by both g++ (main.cpp) and
// nvcc (CudaRenderer.cu), so it must not include any CUDA header or use CUDA
// types: everything CUDA-specific stays in the .cu file.
// Only exists in builds with PATHTRACER_HAS_CUDA.

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "rendering/RenderStats.h"
#include "scene/Scene.h"

namespace pathtracer {

// The current CUDA device (the one render_cuda uses). Does not change which
// device is current. Throws std::runtime_error if no CUDA device is usable.
// The first call creates the CUDA context (often 0.1 s or more): main() calls
// it before the render timer starts, so that cost is not counted as rendering.
[[nodiscard]] CudaDeviceInfo cuda_device_info();

struct CudaRenderResult {
    Image image;
    GpuTimings timings;
};

// Renders on the GPU. Throws std::runtime_error on any CUDA error.
// Converts and uploads the scene, then (for now) returns a test gradient.
[[nodiscard]] CudaRenderResult render_cuda(const Scene& scene, const RenderConfig& config);

}  // namespace pathtracer
