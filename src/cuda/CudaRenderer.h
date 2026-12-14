#pragma once

// Plain C++ interface to the CUDA backend. Compiled by both g++ (main.cpp) and
// nvcc (CudaRenderer.cu), so it must not include any CUDA header or use CUDA
// types: everything CUDA-specific stays in the .cu file.
// Only exists in builds with PATHTRACER_HAS_CUDA.

#include <cstddef>
#include <string>

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "scene/Scene.h"

namespace pathtracer {

// Properties of the GPU the renderer uses. Plain data, so main.cpp can format
// it like the rest of its output.
struct CudaDeviceInfo {
    int index{0};
    std::string name;
    int compute_major{0};  // compute capability, e.g. 8.6 for sm_86
    int compute_minor{0};
    int sm_count{0};
    std::size_t total_memory_bytes{0};
    std::size_t free_memory_bytes{0};
    int core_clock_mhz{0};
    int memory_clock_mhz{0};
    int memory_bus_bits{0};
    // Theoretical DRAM bandwidth: 2 transfers per clock (DDR) * bus width.
    double peak_bandwidth_gb_s{0.0};
    std::size_t l2_cache_bytes{0};
    std::size_t shared_memory_per_block_bytes{0};
    int max_threads_per_block{0};
    int warp_size{0};
};

// The current CUDA device (the one render_cuda uses). Does not change which
// device is current. Throws std::runtime_error if no CUDA device is usable.
[[nodiscard]] CudaDeviceInfo cuda_device_info();

// Renders on the GPU. Throws std::runtime_error on any CUDA error.
// Day 1: ignores the scene and returns a test gradient.
[[nodiscard]] Image render_cuda(const Scene& scene, const RenderConfig& config);

}  // namespace pathtracer
