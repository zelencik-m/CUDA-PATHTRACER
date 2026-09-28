#pragma once

#include "geometry/Ray.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

    class Hittable {
    public:
        virtual ~Hittable() = default;

        // Return the closest hit in [t_min, t_max), or a record with hit == false.
        [[nodiscard]] virtual HitRecord intersect(
            const Ray& ray, double t_min, double t_max) const noexcept = 0;
    };

}
