#pragma once

#include "geometry/Ray.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

    class Sphere {
    public:
        Sphere(const Point3& center, double radius);

        [[nodiscard]] HitRecord intersect(const Ray& ray) const noexcept;

    private:
        Point3 center_;
        double radius_;
    };

}
