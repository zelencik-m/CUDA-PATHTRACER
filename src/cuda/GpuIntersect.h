#pragma once

// Ray-primitive intersection and closest-hit search on the GPU. Only for .cu files.
//
// Mirrors the CPU code: primitive tests return only the distance, the closest
// hit is tracked as (kind, index, t), and the hit record (point, normal,
// material) is built once, after the search.

#include <cstdint>

#include "cuda/GpuMath.h"
#include "cuda/GpuScene.h"

namespace pathtracer {

// Returned by primitive tests that miss.
inline constexpr float gpu_no_hit = __builtin_huge_valf();

struct GpuRay {
    float3 origin;
    float3 direction;
};

// Closest hit found so far. t shrinks as closer hits are found.
struct GpuHit {
    float t;
    GpuPrimitiveKind kind;
    std::uint32_t index;
    bool found;
};

// Distance of the closest hit in [t_min, t_max), or gpu_no_hit.
//
// Not the CPU's textbook formula: in float, b*b - a*c cancels catastrophically
// for large spheres (bench_teapot's ground has radius 1e5: |oc|^2 and r^2 are
// both 1e10, where floats are 1024 apart). Instead (Haines et al., "Precision
// Improvements for Ray/Sphere Intersection", Ray Tracing Gems ch. 7):
//   - the discriminant is r^2 - |f|^2, where f is the vector from the center
//     to the closest point of the ray's line: no large terms cancel;
//   - the two roots are c/q and q/a with q = -(h + sign(h) sqrt(disc)), which
//     never subtracts nearly equal numbers.
// Same roots as the CPU in exact arithmetic.
__device__ __forceinline__ float intersect_sphere(float4 center_radius, const GpuRay& ray,
                                                  float t_min, float t_max) {
    const float3 oc = ray.origin - xyz(center_radius);
    const float radius = center_radius.w;
    const float a = dot(ray.direction, ray.direction);
    if (a == 0.0f) {
        return gpu_no_hit;
    }
    const float h = dot(oc, ray.direction);  // half of b
    const float3 f = oc - (h / a) * ray.direction;
    const float discriminant = a * (radius * radius - dot(f, f));  // = h^2 - a*c
    if (discriminant < 0.0f) {
        return gpu_no_hit;
    }
    const float c = dot(oc, oc) - radius * radius;
    const float q = -(h + copysignf(sqrtf(discriminant), h));
    float t_near = c / q;
    float t_far = q / a;
    if (t_near > t_far) {
        const float swap = t_near;
        t_near = t_far;
        t_far = swap;
    }
    // Written as !(inside) so NaN (q == 0: a ray tangent at its own origin)
    // counts as a miss.
    if (!(t_near >= t_min && t_near < t_max)) {
        t_near = t_far;
        if (!(t_near >= t_min && t_near < t_max)) {
            return gpu_no_hit;
        }
    }
    return t_near;
}

// Tests every primitive (the CPU's intersect_brute_force).
__device__ __forceinline__ GpuHit closest_hit_brute_force(const GpuSceneView& scene,
                                                          const GpuRay& ray, float t_min,
                                                          float t_max) {
    GpuHit hit{t_max, GpuPrimitiveKind::sphere, 0, false};
    for (std::uint32_t i = 0; i < scene.sphere_count; ++i) {
        const float t = intersect_sphere(scene.spheres[i].center_radius, ray, t_min, hit.t);
        if (t != gpu_no_hit) {
            hit = {t, GpuPrimitiveKind::sphere, i, true};
        }
    }
    return hit;
}

__device__ __forceinline__ GpuHit closest_hit(const GpuSceneView& scene, const GpuRay& ray,
                                              float t_min, float t_max) {
    return closest_hit_brute_force(scene, ray, t_min, t_max);
}

}  // namespace pathtracer
