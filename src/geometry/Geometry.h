#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "geometry/Aabb.h"
#include "geometry/Ray.h"
#include "math/ForceInline.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleTransform.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

enum class PrimitiveKind : std::uint32_t { sphere, triangle };

// One primitive: which array it is in, and its index there.
struct PrimitiveRef {
    PrimitiveKind kind{PrimitiveKind::sphere};
    std::uint32_t index{0};
};

// Non-owning view of all primitives of a scene, one flat array per kind.
// Triangles are split: triangle_transforms[i] is the data the intersection
// test reads (hot), triangles[i] the vertices, normal and material, read only
// to build the BVH and the final hit record (cold).
struct GeometryView {
    std::span<const Sphere> spheres;
    std::span<const Triangle> triangles;
    std::span<const TriangleTransform> triangle_transforms;

    [[nodiscard]] std::size_t primitive_count() const noexcept {
        return spheres.size() + triangles.size();
    }
};

[[nodiscard]] inline Aabb primitive_bounds(
    const GeometryView& geometry, PrimitiveRef ref) noexcept {
    switch (ref.kind) {
    case PrimitiveKind::sphere:
        return sphere_bounds(geometry.spheres[ref.index]);
    case PrimitiveKind::triangle:
        return triangle_bounds(geometry.triangles[ref.index]);
    }
    return {};
}

// A switch instead of a virtual call: both tests inline into the caller.
// Returns the hit distance in [t_min, t_max), or no_hit.
[[nodiscard]] PATHTRACER_FORCE_INLINE double intersect_primitive(
    const GeometryView& geometry, PrimitiveRef ref, const Ray& ray,
    double t_min, double t_max) noexcept {
    switch (ref.kind) {
    case PrimitiveKind::sphere:
        return intersect_sphere(geometry.spheres[ref.index], ray, t_min, t_max);
    case PrimitiveKind::triangle:
        return intersect_triangle(geometry.triangle_transforms[ref.index], ray, t_min, t_max);
    }
    return no_hit;
}

// Point, normal and material for the final hit of a ray at distance t.
[[nodiscard]] inline HitRecord make_hit_record(
    const GeometryView& geometry, PrimitiveRef ref, const Ray& ray, double t) noexcept {
    switch (ref.kind) {
    case PrimitiveKind::sphere:
        return sphere_hit_record(geometry.spheres[ref.index], ray, t);
    case PrimitiveKind::triangle:
        return triangle_hit_record(geometry.triangles[ref.index], ray, t);
    }
    return {};
}

}  // namespace pathtracer
