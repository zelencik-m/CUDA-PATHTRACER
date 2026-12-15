// The GPU must draw exactly the same random numbers as the CPU for the same
// (seed, pixel, sample). This is integer arithmetic, so equality is exact:
// a single different value means the shared code is not shared.

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda/CudaDebug.h"
#include "rendering/Sampler.h"

namespace {
using namespace pathtracer;

constexpr std::uint32_t values_per_pixel = 4;

void check_range(std::uint32_t seed, std::uint32_t first_pixel, std::uint32_t pixel_count,
                 std::uint32_t sample) {
    const std::vector<std::uint32_t> gpu =
        cuda_rng_values(seed, first_pixel, pixel_count, sample, values_per_pixel);
    if (gpu.size() != static_cast<std::size_t>(pixel_count) * values_per_pixel) {
        throw std::runtime_error("cuda_rng_values returned the wrong number of values");
    }

    for (std::uint32_t i = 0; i < pixel_count; ++i) {
        const std::uint32_t pixel = first_pixel + i;
        Sampler cpu = Sampler::for_sample(seed, pixel, sample);
        for (std::uint32_t k = 0; k < values_per_pixel; ++k) {
            const std::uint32_t expected = cpu.next_u32();
            const std::uint32_t actual = gpu[static_cast<std::size_t>(i) * values_per_pixel + k];
            if (actual != expected) {
                throw std::runtime_error(
                    "GPU and CPU differ: seed " + std::to_string(seed) + ", pixel "
                    + std::to_string(pixel) + ", sample " + std::to_string(sample)
                    + ", value " + std::to_string(k) + ": GPU " + std::to_string(actual)
                    + ", CPU " + std::to_string(expected));
            }
        }
    }
}

void test_gpu_matches_cpu() {
    // Many pixels from 0: the common case.
    check_range(42, 0, 100'000, 0);
    // Other seeds, including the extremes.
    check_range(0, 0, 10'000, 0);
    check_range(0xFFFF'FFFFu, 0, 10'000, 0);
    // Large sample indices (high spp) and pixel indices (large images):
    // these exercise the upper bits of the 64-bit (pixel << 32 | sample) key.
    check_range(42, 0, 10'000, 4'095);
    check_range(42, 0, 1'000, 0xFFFF'FFFFu);
    check_range(42, 2'073'000, 10'000, 17);           // around 1920x1080
    check_range(7, 0xFFFF'0000u, 0x1'0000u, 3);        // the top of the pixel range
}

}  // namespace

int main() {
    try {
        test_gpu_matches_cpu();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
