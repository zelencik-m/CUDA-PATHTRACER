#pragma once

// Plain C++ entry points into small GPU kernels, used by tests to compare GPU
// results with the CPU. No CUDA types: tests are compiled by g++.

#include <cstdint>
#include <vector>

namespace pathtracer {

// The first `values_per_pixel` PCG32 outputs of the per-sample generator for
// (seed, pixel, sample), for pixels first_pixel .. first_pixel + pixel_count - 1,
// computed on the GPU. Result layout: out[i * values_per_pixel + k] is value k
// of pixel first_pixel + i. Must equal Sampler::for_sample(seed, pixel, sample)
// .next_u32() called values_per_pixel times.
[[nodiscard]] std::vector<std::uint32_t> cuda_rng_values(
    std::uint32_t seed, std::uint32_t first_pixel, std::uint32_t pixel_count,
    std::uint32_t sample, std::uint32_t values_per_pixel);

}  // namespace pathtracer
