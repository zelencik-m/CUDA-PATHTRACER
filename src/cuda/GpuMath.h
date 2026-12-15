#pragma once

// Small float3 vector math for device code. Only for .cu files.
//
// The CPU Vec3 is double and stays CPU-only: templating it would drag double
// into device code, which runs at 1/64 speed on this GPU. Every literal here
// has an f suffix: a bare 0.5 is a double and would silently promote the
// expression (ptxas warns about it: --warn-on-double-precision-use).

#include <cuda_runtime.h>

#define PT_GPU __host__ __device__ __forceinline__

namespace pathtracer {

PT_GPU float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
PT_GPU float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
PT_GPU float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
// Component-wise, for colors (throughput * albedo).
PT_GPU float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
PT_GPU float3 operator*(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
PT_GPU float3 operator*(float3 a, float s) { return s * a; }
PT_GPU float3 operator/(float3 a, float s) { return make_float3(a.x / s, a.y / s, a.z / s); }
PT_GPU float3& operator+=(float3& a, float3 b) { return a = a + b; }

PT_GPU float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
PT_GPU float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
PT_GPU float length_squared(float3 a) { return dot(a, a); }
PT_GPU float length(float3 a) { return sqrtf(dot(a, a)); }
PT_GPU float3 normalize(float3 a) { return a / length(a); }
PT_GPU float max_abs_component(float3 a) { return fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fabsf(a.z))); }

PT_GPU float3 xyz(float4 a) { return make_float3(a.x, a.y, a.z); }

// Same formulas as the CPU reflect/refract in math/Vec3.h.
PT_GPU float3 reflect(float3 direction, float3 normal) {
    return direction - 2.0f * dot(direction, normal) * normal;
}

PT_GPU float3 refract(float3 unit_direction, float3 normal, float refraction_ratio) {
    const float cos_theta = fminf(dot(-unit_direction, normal), 1.0f);
    const float3 perpendicular = refraction_ratio * (unit_direction + cos_theta * normal);
    const float3 parallel = -sqrtf(fabsf(1.0f - length_squared(perpendicular))) * normal;
    return perpendicular + parallel;
}

}  // namespace pathtracer
