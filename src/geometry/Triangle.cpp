#include "geometry/Triangle.h"

#include <stdexcept>

namespace pathtracer {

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

Triangle make_triangle(const Point3& a, const Point3& b, const Point3& c,
                       MaterialId material_id) {
    return Triangle{
        .a = a, .b = b, .c = c, .normal = triangle_normal(a, b, c), .material_id = material_id};
}

}  // namespace pathtracer
