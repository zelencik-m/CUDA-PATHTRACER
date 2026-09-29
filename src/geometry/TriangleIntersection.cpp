#include "geometry/TriangleIntersection.h"

#include <cmath>
#include <stdexcept>

namespace pathtracer {

std::optional<double> intersect_triangle(
    const Ray& ray, double t_min, double t_max,
    const Point3& a, const Point3& b, const Point3& c) noexcept {
    const Vec3 edge1 = b - a;
    const Vec3 edge2 = c - a;
    const Vec3 p = cross(ray.direction(), edge2);
    const double determinant = dot(edge1, p);
    // Zero includes parallel, coplanar, and zero-direction rays. Accept both
    // signs for two-sided hits and avoid a scale-dependent fixed epsilon.
    if (determinant == 0.0 || !std::isfinite(determinant)) {
        return std::nullopt;
    }

    const Vec3 offset = ray.origin() - a;
    const double u = dot(offset, p) / determinant;
    if (!(u >= 0.0 && u <= 1.0)) {
        return std::nullopt;
    }
    const Vec3 q = cross(offset, edge1);
    const double v = dot(ray.direction(), q) / determinant;
    if (!(v >= 0.0 && u + v <= 1.0)) {
        return std::nullopt;
    }
    const double t = dot(edge2, q) / determinant;
    if (!std::isfinite(t) || !(t >= t_min && t < t_max)) {
        return std::nullopt;
    }
    return t;
}

Vec3 triangle_normal(const Point3& a, const Point3& b, const Point3& c) {
    for (std::size_t i = 0; i < 3; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            !std::isfinite(c[i])) {
            throw std::invalid_argument("triangle vertices must be finite");
        }
    }
    const Vec3 normal = cross(b - a, c - a);
    const double normal_length = std::hypot(normal.x(), normal.y(), normal.z());
    if (!(normal_length > 0.0) || !std::isfinite(normal_length)) {
        throw std::invalid_argument("triangle must have a finite, nonzero area");
    }
    return normal / normal_length;
}

}  // namespace pathtracer
