#pragma once

#include <cstddef>

#include "geometry/Aabb.h"
#include "geometry/Ray.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

class Hittable {
public:
    virtual ~Hittable() = default;

    // Return the closest hit in [t_min, t_max), or a record with hit == false.
    [[nodiscard]] virtual HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept = 0;
    [[nodiscard]] virtual MaterialId material_id() const noexcept = 0;

    // Primitives are the units a BVH sorts: the object itself, or one mesh face.
    [[nodiscard]] virtual std::size_t primitive_count() const noexcept { return 1; }
    [[nodiscard]] virtual Aabb primitive_bounds(std::size_t index) const noexcept = 0;
    // Must match intersect() for that primitive.
    [[nodiscard]] virtual HitRecord intersect_primitive(
        std::size_t index, const Ray& ray, double t_min, double t_max) const noexcept {
        static_cast<void>(index);
        return intersect(ray, t_min, t_max);
    }
};

}  // namespace pathtracer
