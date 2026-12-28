#pragma once

// The megakernel: one thread per pixel runs whole paths (camera ray, every
// bounce, shading) in one kernel. Only for .cu files.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "cuda/GpuScene.h"
#include "cuda/GpuTypes.h"

namespace pathtracer {

// Everything a launch needs besides the scene and the buffers. Passed by value.
struct MegaKernelParams {
    GpuCamera camera;
    int width;
    int height;
    int max_bounces;
    std::uint32_t seed;
    // This launch renders samples [sample_begin, sample_end) of every pixel.
    std::uint32_t sample_begin;
    std::uint32_t sample_end;
    // Jitter camera rays inside the pixel. The CPU does so only when the whole
    // render uses more than one sample per pixel; this must match it.
    bool jitter;
    // Linear (1D) blocks: thread i of the grid renders pixel i in row-major
    // order. Otherwise 2D blocks, each covering a rectangle of pixels.
    bool linear_pixels;
};

// Compiled resources of the megakernel (or its persistent variant) and how
// many blocks of `block` threads fit on one SM (the theoretical occupancy).
struct MegaKernelResources {
    int registers;
    std::size_t local_bytes;
    int blocks_per_sm;
};
MegaKernelResources megakernel_resources(dim3 block, bool persistent = false);

// Both launchers add the radiance of samples [sample_begin, sample_end) to
// accumulation[pixel] (xyz = sum of linear RGB over all samples so far) and
// the number of rays traced to *ray_count. Asynchronous: they return once the
// work is queued. Both produce the same image, bit for bit.
//
// One thread per pixel. `block` is the thread-block shape: (x, y) pixels, or
// (x, 1) with params.linear_pixels.
void launch_megakernel(const GpuSceneView& scene, const MegaKernelParams& params, dim3 block,
                       float4* accumulation, unsigned long long* ray_count,
                       cudaStream_t stream = nullptr);

// Persistent threads: `blocks` 1D blocks of `block_threads` (a multiple of 32)
// threads, normally just as many as fit on the GPU at once; each warp takes
// 8x4 pixel tiles from *next_tile (reset to 0 here) until all are done.
void launch_megakernel_persistent(const GpuSceneView& scene, const MegaKernelParams& params,
                                  int block_threads, int blocks, float4* accumulation,
                                  unsigned long long* ray_count, unsigned* next_tile,
                                  cudaStream_t stream = nullptr);

}  // namespace pathtracer
