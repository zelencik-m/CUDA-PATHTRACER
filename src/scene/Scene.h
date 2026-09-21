#pragma once

#include <vector>

#include "geometry/Ray.h"
#include "geometry/Sphere.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

class Scene {
public:
    void add_sphere(const Sphere& sphere);

    [[nodiscard]] HitRecord intersect(const Ray& ray) const noexcept;
    [[nodiscard]] const std::vector<Sphere>& spheres() const noexcept;

private:
    std::vector<Sphere> spheres_;
};

}  // namespace pathtracer
