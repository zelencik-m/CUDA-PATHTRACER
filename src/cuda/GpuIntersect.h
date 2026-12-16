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

// Baldwin-Weber test, the CPU's intersect_triangle in float: two-sided, edges
// included. The plane row (rows[2]) is read first, so hits beyond the closest
// hit so far are rejected before the barycentric rows are loaded.
__device__ __forceinline__ float intersect_triangle(const GpuTriangle& triangle,
                                                    const GpuRay& ray, float t_min,
                                                    float t_max) {
    const float3 o = ray.origin;
    const float3 d = ray.direction;
    const float4 plane = triangle.rows[2];
    const float s_origin = plane.x * o.x + plane.y * o.y + plane.z * o.z + plane.w;
    const float s_direction = plane.x * d.x + plane.y * d.y + plane.z * d.z;
    const float t = -s_origin / s_direction;
    // Rays parallel to the plane give +-inf or NaN, which fail this test.
    if (!(t >= t_min && t < t_max)) {
        return gpu_no_hit;
    }
    const float3 p = o + t * d;
    const float4 row0 = triangle.rows[0];
    const float b1 = row0.x * p.x + row0.y * p.y + row0.z * p.z + row0.w;
    if (!(b1 >= 0.0f && b1 <= 1.0f)) {
        return gpu_no_hit;
    }
    const float4 row1 = triangle.rows[1];
    const float b2 = row1.x * p.x + row1.y * p.y + row1.z * p.z + row1.w;
    if (!(b2 >= 0.0f && b1 + b2 <= 1.0f)) {
        return gpu_no_hit;
    }
    return t;
}

__device__ __forceinline__ float intersect_primitive(const GpuSceneView& scene,
                                                     GpuPrimitiveRef ref, const GpuRay& ray,
                                                     float t_min, float t_max) {
    return ref.kind == GpuPrimitiveKind::sphere
        ? intersect_sphere(scene.spheres[ref.index].center_radius, ray, t_min, t_max)
        : intersect_triangle(scene.triangles[ref.index], ray, t_min, t_max);
}

// One axis of the CPU's slab test (geometry/Aabb.h) in float. Written with the
// same comparisons, not fminf/fmaxf, so NaN (0 * inf, a ray in a slab's plane)
// is ignored the same way.
__device__ __forceinline__ void clip_slab(float lo, float hi, float origin, float inv,
                                          float& t_min, float& t_max) {
    const bool negative = inv < 0.0f;
    const float near_plane = negative ? hi : lo;
    const float far_plane = negative ? lo : hi;
    const float t_near = (near_plane - origin) * inv;
    const float t_far = (far_plane - origin) * inv;
    t_min = t_near > t_min ? t_near : t_min;
    t_max = t_far < t_max ? t_far : t_max;
}

// Entry distance of a child box clipped to [t_min, t_max], or gpu_no_hit.
// xy = (min.x, max.x, min.y, max.y); the z bounds come separately because
// GpuBvhNode stores both children's z bounds in one float4.
__device__ __forceinline__ float intersect_child_box(float4 xy, float z_lo, float z_hi,
                                                     float3 origin, float3 inv, float t_min,
                                                     float t_max) {
    clip_slab(xy.x, xy.y, origin.x, inv.x, t_min, t_max);
    clip_slab(xy.z, xy.w, origin.y, inv.y, t_min, t_max);
    clip_slab(z_lo, z_hi, origin.z, inv.z, t_min, t_max);
    return t_min <= t_max ? t_min : gpu_no_hit;
}

// Bvh::intersect on the GPU: an explicit stack instead of recursion, nearer
// child visited first, subtrees entered beyond the closest hit skipped.
// Visits the same nodes in the same order as the CPU.
//
// The stack holds child references (GpuTypes.h) and the distance at which
// each child's box was entered. Popping an interior reference loads one
// 64-byte node holding both children's boxes; popping a leaf reference tests
// its primitives with no node load at all. The root's own box is not tested:
// its children's boxes lie inside it, so this changes no result.
//
// The stack is a per-thread array indexed at run time, so it lives in local
// memory (per-thread DRAM, cached in L1/L2), not in registers. 64 entries
// match bvh_max_depth on the CPU, which rejects deeper trees.
__device__ __forceinline__ GpuHit closest_hit_bvh(const GpuSceneView& scene, const GpuRay& ray,
                                                  float t_min, float t_max) {
    GpuHit hit{t_max, GpuPrimitiveKind::sphere, 0, false};
    const float3 inv = make_float3(1.0f / ray.direction.x, 1.0f / ray.direction.y,
                                   1.0f / ray.direction.z);

    constexpr int stack_capacity = 64;
    std::uint32_t stack_ref[stack_capacity];
    float stack_t[stack_capacity];
    int size = 0;
    stack_ref[size] = scene.bvh_root;
    stack_t[size] = t_min;
    ++size;

    while (size > 0) {
        --size;
        // Entered beyond the closest hit so far.
        if (stack_t[size] >= hit.t) {
            continue;
        }
        const std::uint32_t ref = stack_ref[size];

        if (gpu_bvh_is_leaf(ref)) {
            const std::uint32_t first = gpu_bvh_leaf_first(ref);
            const std::uint32_t end = first + gpu_bvh_leaf_count(ref);
            for (std::uint32_t i = first; i < end; ++i) {
                const GpuPrimitiveRef prim = scene.bvh_primitives[i];
                const float t = intersect_primitive(scene, prim, ray, t_min, hit.t);
                if (t != gpu_no_hit) {
                    hit = {t, prim.kind, prim.index, true};
                }
            }
            continue;
        }

        // Four aligned 16-byte loads (LDG.E.128), all independent of each other.
        const GpuBvhNode& node = scene.bvh_nodes[ref];
        const float4 left_xy = node.left_xy;
        const float4 right_xy = node.right_xy;
        const float4 z = node.z;
        const uint4 children = node.children;
        const float t_left =
            intersect_child_box(left_xy, z.x, z.y, ray.origin, inv, t_min, hit.t);
        const float t_right =
            intersect_child_box(right_xy, z.z, z.w, ray.origin, inv, t_min, hit.t);
        const bool hit_left = t_left != gpu_no_hit;
        const bool hit_right = t_right != gpu_no_hit;
        // Push the nearer child last so it is visited first.
        if (hit_left && hit_right) {
            const bool left_first = t_left <= t_right;
            stack_ref[size] = left_first ? children.y : children.x;
            stack_t[size] = left_first ? t_right : t_left;
            stack_ref[size + 1] = left_first ? children.x : children.y;
            stack_t[size + 1] = left_first ? t_left : t_right;
            size += 2;
        } else if (hit_left) {
            stack_ref[size] = children.x;
            stack_t[size] = t_left;
            ++size;
        } else if (hit_right) {
            stack_ref[size] = children.y;
            stack_t[size] = t_right;
            ++size;
        }
    }
    return hit;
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
    for (std::uint32_t i = 0; i < scene.triangle_count; ++i) {
        const float t = intersect_triangle(scene.triangles[i], ray, t_min, hit.t);
        if (t != gpu_no_hit) {
            hit = {t, GpuPrimitiveKind::triangle, i, true};
        }
    }
    return hit;
}

// The BVH if the scene has one (--accel bvh), otherwise brute force.
__device__ __forceinline__ GpuHit closest_hit(const GpuSceneView& scene, const GpuRay& ray,
                                              float t_min, float t_max) {
    return scene.bvh_primitive_count > 0 ? closest_hit_bvh(scene, ray, t_min, t_max)
                                    : closest_hit_brute_force(scene, ray, t_min, t_max);
}

}  // namespace pathtracer
