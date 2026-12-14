#include "cuda/CudaDebug.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cuda/CudaCheck.h"
#include "cuda/DeviceBuffer.h"
#include "rendering/Pcg32.h"

namespace pathtracer {
namespace {

// One thread per pixel. Thread i writes the first values_per_pixel outputs of
// the generator for (seed, first_pixel + i, sample).
__global__ void rng_values_kernel(std::uint32_t* out, std::uint32_t seed,
                                  std::uint32_t first_pixel, std::uint32_t pixel_count,
                                  std::uint32_t sample, std::uint32_t values_per_pixel) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    // The grid is rounded up to whole blocks, so the last block can have
    // threads with no pixel.
    if (i >= pixel_count) {
        return;
    }

    // 32-bit addition: wraps the same way as the CPU test.
    Pcg32 rng = pcg32_for_sample(seed, first_pixel + i, sample);
    for (std::uint32_t k = 0; k < values_per_pixel; ++k) {
        out[static_cast<std::size_t>(i) * values_per_pixel + k] = pcg32_next(rng);
    }
}

}  // namespace

std::vector<std::uint32_t> cuda_rng_values(
    std::uint32_t seed, std::uint32_t first_pixel, std::uint32_t pixel_count,
    std::uint32_t sample, std::uint32_t values_per_pixel) {
    const std::size_t count = static_cast<std::size_t>(pixel_count) * values_per_pixel;
    if (count == 0) {
        return {};  // a launch with zero blocks is an error
    }

    DeviceBuffer<std::uint32_t> out(count);

    constexpr std::uint32_t block_size = 256;
    const std::uint32_t grid_size = (pixel_count + block_size - 1) / block_size;
    rng_values_kernel<<<grid_size, block_size>>>(
        out.get(), seed, first_pixel, pixel_count, sample, values_per_pixel);
    // Catches launch errors (bad configuration). Errors while the kernel runs
    // are reported by the next synchronizing call: the cudaMemcpy below.
    CUDA_CHECK(cudaGetLastError());

    // download() is a day 3 TODO, so copy directly for now.
    std::vector<std::uint32_t> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), out.get(), out.bytes(), cudaMemcpyDeviceToHost));
    return host;
}

}  // namespace pathtracer
