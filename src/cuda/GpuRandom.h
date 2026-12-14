#pragma once

// Device-side random helpers built on the shared PCG32 (rendering/Pcg32.h).
// Only for .cu files.
//
// TODO(day 4, not now): cosine-weighted hemisphere sampling in float, drawing
//   u1 then u2 in the same order as Sampler::sample_cosine_hemisphere.

#include <cstdint>

#include "rendering/Pcg32.h"

namespace pathtracer {

// Uniform float in [0, 1). Uses one pcg32_next(), like the CPU's next_1d(),
// so CPU and GPU sequences stay aligned.
// Keeps the top 24 bits: a float holds them exactly, so the largest result is
// (2^24 - 1) / 2^24 < 1. Converting all 32 bits would round values near 2^32
// up to exactly 1.0f.
__device__ inline float pcg32_next_float(Pcg32& rng) {
    return static_cast<float>(pcg32_next(rng) >> 8u) * 0x1p-24f;
}

}  // namespace pathtracer
