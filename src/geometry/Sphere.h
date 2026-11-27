#pragma once

#include "geometry/Hittable.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

    class Sphere : public Hittable {
    public:
        Sphere(const Point3& center, double radius, MaterialId material_id);

        [[nodiscard]] HitRecord intersect(
            const Ray& ray, double t_min, double t_max) const noexcept override;
        [[nodiscard]] MaterialId material_id() const noexcept override;
        [[nodiscard]] Aabb primitive_bounds(std::size_t index) const noexcept override;

    private:
        Point3 center_;
        double radius_;
        MaterialId material_id_;
    };

}
