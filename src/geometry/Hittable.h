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

    // A Hittable is made of primitive_count() primitives (a sphere, a triangle,
    // or one mesh face each) that an acceleration structure can sort
    // individually. Indices passed below must be in [0, primitive_count()).
    [[nodiscard]] virtual std::size_t primitive_count() const noexcept { return 1; }

    // Pure virtual on purpose: a primitive without bounds would be invisible
    // to the BVH, so forgetting it must be a compile error.
    [[nodiscard]] virtual Aabb primitive_bounds(std::size_t index) const noexcept = 0;

    // Closest hit with one primitive in [t_min, t_max). Must report exactly
    // what intersect() reports for that primitive, so BVH and brute-force
    // traversal produce identical results.
    [[nodiscard]] virtual HitRecord intersect_primitive(
        std::size_t index, const Ray& ray, double t_min, double t_max) const noexcept {
        static_cast<void>(index);
        return intersect(ray, t_min, t_max);
    }
};

}  // namespace pathtracer
