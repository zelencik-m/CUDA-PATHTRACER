#pragma once

#include <cmath>

#include "geometry/Aabb.h"
#include "geometry/Ray.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

// Plain data with its own copy of the vertices: no index buffer to follow,
// and arrays of triangles can be copied to a GPU as they are. Build one with
// make_triangle, which validates and computes the normal. The intersection
// test reads a TriangleTransform (TriangleTransform.h) instead.
struct Triangle {
    Point3 a;
    Point3 b;
    Point3 c;
    // Unit normal; the winding a -> b -> c defines the outward side.
    Vec3 normal;
    MaterialId material_id{invalid_material_id};
};

// Validate the vertices and return a unit normal, or throw
// std::invalid_argument for non-finite vertices or zero area.
[[nodiscard]] Vec3 triangle_normal(const Point3& a, const Point3& b, const Point3& c);

// Throws like triangle_normal.
[[nodiscard]] Triangle make_triangle(const Point3& a, const Point3& b, const Point3& c,
                                     MaterialId material_id);

// The hit record for a hit at distance t found by intersect_triangle.
[[nodiscard]] inline HitRecord triangle_hit_record(
    const Triangle& triangle, const Ray& ray, double t) noexcept {
    HitRecord record;
    record.hit = true;
    record.t = t;
    record.point = ray.at(t);
    record.material_id = triangle.material_id;
    record.set_face_normal(ray, triangle.normal);
    return record;
}

[[nodiscard]] inline Aabb triangle_bounds(const Triangle& triangle) noexcept {
    Aabb bounds;
    bounds.expand(triangle.a);
    bounds.expand(triangle.b);
    bounds.expand(triangle.c);
    return bounds;
}

}  // namespace pathtracer
