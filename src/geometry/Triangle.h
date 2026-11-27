#pragma once

#include "geometry/Hittable.h"

namespace pathtracer {

class Triangle : public Hittable {
public:
    // Vertex winding defines the outward normal. Degenerate triangles throw.
    Triangle(const Point3& a, const Point3& b, const Point3& c,
             MaterialId material_id);

    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept override;
    [[nodiscard]] MaterialId material_id() const noexcept override;
    [[nodiscard]] Aabb primitive_bounds(std::size_t index) const noexcept override;

private:
    Point3 a_;
    Point3 b_;
    Point3 c_;
    Vec3 outward_normal_;
    MaterialId material_id_;
};

}  // namespace pathtracer
