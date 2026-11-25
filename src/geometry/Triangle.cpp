#include "geometry/Triangle.h"

#include "geometry/TriangleIntersection.h"

namespace pathtracer {

Triangle::Triangle(const Point3& a, const Point3& b, const Point3& c,
                   MaterialId material_id)
    : a_(a), b_(b), c_(c), material_id_(material_id) {
    outward_normal_ = triangle_normal(a_, b_, c_);
}

HitRecord Triangle::intersect(
    const Ray& ray, double t_min, double t_max) const noexcept {
    const auto t = intersect_triangle(ray, t_min, t_max, a_, b_, c_);
    if (!t) {
        return {};
    }

    HitRecord record;
    record.hit = true;
    record.t = *t;
    record.point = ray.at(*t);
    record.material_id = material_id_;
    record.set_face_normal(ray, outward_normal_);
    return record;
}

MaterialId Triangle::material_id() const noexcept {
    return material_id_;
}

Aabb Triangle::primitive_bounds(std::size_t /*index*/) const noexcept {
    Aabb bounds;
    bounds.expand(a_);
    bounds.expand(b_);
    bounds.expand(c_);
    return bounds;
}

}  // namespace pathtracer
