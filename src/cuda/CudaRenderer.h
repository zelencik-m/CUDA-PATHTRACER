#pragma once

// Plain C++ interface to the CUDA backend. Compiled by both g++ (main.cpp) and
// nvcc (CudaRenderer.cu), so it must not include any CUDA header or use CUDA
// types: everything CUDA-specific stays in the .cu file.
// Only exists in builds with PATHTRACER_HAS_CUDA.

#include <cstdint>

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "rendering/RenderStats.h"
#include "rendering/Renderer.h"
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
    // Rays traced (camera rays plus bounces), counted like the CPU's
    // RenderCounters::rays, so Mrays/s compares across backends.
    std::uint64_t rays{0};
};

// Renders on the GPU. Throws std::runtime_error on any CUDA error.
// Converts and uploads the scene, then path traces it with the megakernel.
// Renders config.samples_per_pixel samples in launches of
// config.gpu_samples_per_launch, accumulating on the GPU. progress_callback,
// if set, is called after each launch finishes with (launches done, launches).
[[nodiscard]] CudaRenderResult render_cuda(const Scene& scene, const RenderConfig& config,
                                           const RenderProgressCallback& progress_callback = {});

}  // namespace pathtracer
