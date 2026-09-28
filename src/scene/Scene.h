#pragma once

#include <vector>

#include "geometry/Ray.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

class Scene {
public:
    [[nodiscard]] MaterialId add_material(Material material);
    [[nodiscard]] const Material& material(MaterialId id) const;

    void add_sphere(const Sphere& sphere);
    void add_triangle(const Triangle& triangle);

    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept;
    [[nodiscard]] const std::vector<Sphere>& spheres() const noexcept;
    [[nodiscard]] const std::vector<Triangle>& triangles() const noexcept;

private:
    std::vector<Material> materials_;
    std::vector<Sphere> spheres_;
    std::vector<Triangle> triangles_;
};

}  // namespace pathtracer
