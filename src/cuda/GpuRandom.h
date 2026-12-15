#pragma once

// Device-side random helpers built on the shared PCG32 (rendering/Pcg32.h).
// Only for .cu files.

#include <cstdint>

#include "cuda/GpuMath.h"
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

// Unit direction with probability cos(theta) / pi around `normal`. The float
// version of Sampler::sample_cosine_hemisphere: same formulas, same draws in
// the same order (u1, then u2), so CPU and GPU paths stay aligned.
__device__ inline float3 sample_cosine_hemisphere(Pcg32& rng, float3 normal) {
    const float u1 = pcg32_next_float(rng);
    const float u2 = pcg32_next_float(rng);

    const float radius = sqrtf(u1);
    float sin_phi;
    float cos_phi;
    // sin/cos of 2*pi*u2. sincospif takes the angle in units of pi, so it
    // needs no general argument reduction: sincosf's slow path for huge
    // arguments uses FP64 instructions (never run here, but compiled in).
    sincospif(2.0f * u2, &sin_phi, &cos_phi);
    const float local_x = radius * cos_phi;
    const float local_y = radius * sin_phi;
    const float local_z = sqrtf(1.0f - u1);

    const float3 helper = fabsf(normal.x) > 0.9f ? make_float3(0.0f, 1.0f, 0.0f)
                                                 : make_float3(1.0f, 0.0f, 0.0f);
    const float3 tangent = normalize(cross(helper, normal));
    const float3 bitangent = cross(normal, tangent);
    return local_x * tangent + local_y * bitangent + local_z * normal;
}

}  // namespace pathtracer
