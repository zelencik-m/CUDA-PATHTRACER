#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "geometry/Ray.h"
#include "geometry/Triangle.h"
#include "math/ForceInline.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

// Precomputed per-triangle data for the ray-triangle test (Baldwin and Weber,
// "Fast Ray-Triangle Intersections by Coordinate Transformation", JCGT 2016).
//
// An affine map sends the triangle to the unit triangle in the plane s = 0:
//   P - a = b1 * e1 + b2 * e2 + s * X,
// where e1 = b - a, e2 = c - a and X is the coordinate axis along the largest
// normal component. Row r of m holds row r of that map's inverse and its
// translation, so b1, b2 and s of a point P are dot(row, P) + offset.
//
// This is the "hot" triangle data, the only data the test reads; Triangle
// (vertices, normal, material) is read only for BVH bounds and the final hit.
struct TriangleTransform {
    std::array<double, 12> m;
};

// The triangle must be valid (nonzero area), as make_triangle guarantees.
[[nodiscard]] inline TriangleTransform make_triangle_transform(const Triangle& triangle) noexcept {
    const Vec3 e1 = triangle.b - triangle.a;
    const Vec3 e2 = triangle.c - triangle.a;
    const Vec3 n = cross(e1, e2);
    std::size_t k = 0;
    if (std::abs(n[1]) > std::abs(n[k])) k = 1;
    if (std::abs(n[2]) > std::abs(n[k])) k = 2;
    Vec3 axis{};
    axis[k] = 1.0;
    // Rows of the inverse of the matrix with columns e1, e2, axis; its
    // determinant is dot(cross(e1, e2), axis) = n[k], the largest component.
    const Vec3 rows[3] = {cross(e2, axis) / n[k], cross(axis, e1) / n[k], n / n[k]};
    TriangleTransform transform{};
    for (std::size_t r = 0; r < 3; ++r) {
        transform.m[4 * r + 0] = rows[r].x();
        transform.m[4 * r + 1] = rows[r].y();
        transform.m[4 * r + 2] = rows[r].z();
        transform.m[4 * r + 3] = -dot(rows[r], triangle.a);
    }
    return transform;
}

// Two-sided test: the hit distance in [t_min, t_max), or no_hit. Edges and
// vertices are included. Computes t first, so hits beyond the closest hit so
// far are rejected before the barycentric coordinates.
[[nodiscard]] PATHTRACER_FORCE_INLINE double intersect_triangle(
    const TriangleTransform& triangle, const Ray& ray, double t_min, double t_max) noexcept {
    const std::array<double, 12>& m = triangle.m;
    const Point3& o = ray.origin();
    const Vec3& d = ray.direction();
    // s of the origin, and its rate of change along the ray.
    const double s_origin = m[8] * o.x() + m[9] * o.y() + m[10] * o.z() + m[11];
    const double s_direction = m[8] * d.x() + m[9] * d.y() + m[10] * d.z();
    const double t = -s_origin / s_direction;
    // Rays parallel to the plane (and zero directions) give +-inf or NaN,
    // which fail this test.
    if (!(t >= t_min && t < t_max)) {
        return no_hit;
    }
    const double x = o.x() + t * d.x();
    const double y = o.y() + t * d.y();
    const double z = o.z() + t * d.z();
    const double b1 = m[0] * x + m[1] * y + m[2] * z + m[3];
    if (!(b1 >= 0.0 && b1 <= 1.0)) {
        return no_hit;
    }
    const double b2 = m[4] * x + m[5] * y + m[6] * z + m[7];
    if (!(b2 >= 0.0 && b1 + b2 <= 1.0)) {
        return no_hit;
    }
    return t;
}

}  // namespace pathtracer
