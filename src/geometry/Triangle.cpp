#include "geometry/Triangle.h"

#include <cmath>
#include <stdexcept>

namespace pathtracer {

Triangle::Triangle(const Point3& a, const Point3& b, const Point3& c,
                   MaterialId material_id)
    : a_(a), b_(b), c_(c), material_id_(material_id) {
    const Vec3 normal = cross(b_ - a_, c_ - a_);
    const double normal_length = std::hypot(normal.x(), normal.y(), normal.z());
    if (!(normal_length > 0.0) || !std::isfinite(normal_length)) {
        throw std::invalid_argument("triangle must have a finite, nonzero area");
    }
    outward_normal_ = normal / normal_length;
}

HitRecord Triangle::intersect(
    const Ray& ray, double t_min, double t_max) const noexcept {
    // Solve O + tD = A + u*edge1 + v*edge2 (Moller-Trumbore).
    const Vec3 edge1 = b_ - a_;
    const Vec3 edge2 = c_ - a_;
    const Vec3 p = cross(ray.direction(), edge2);
    const double determinant = dot(edge1, p);
    // Zero means parallel (including coplanar and zero-direction rays).
    // Accept either sign for two-sided hits. Avoid a fixed epsilon, which
    // would reject small triangles or rays with short direction vectors.
    if (determinant == 0.0 || !std::isfinite(determinant)) {
        return {};
    }

    const Vec3 offset = ray.origin() - a_;
    const double u = dot(offset, p) / determinant;
    if (!(u >= 0.0 && u <= 1.0)) {
        return {};
    }
    const Vec3 q = cross(offset, edge1);
    const double v = dot(ray.direction(), q) / determinant;
    // Inclusive barycentric boundaries admit edges and vertices.
    if (!(v >= 0.0 && u + v <= 1.0)) {
        return {};
    }
    const double t = dot(edge2, q) / determinant;
    if (!std::isfinite(t) || !(t >= t_min && t < t_max)) {
        return {};
    }

    HitRecord record;
    record.hit = true;
    record.t = t;
    record.point = ray.at(t);
    record.material_id = material_id_;
    record.set_face_normal(ray, outward_normal_);
    return record;
}

MaterialId Triangle::material_id() const noexcept {
    return material_id_;
}

}  // namespace pathtracer
