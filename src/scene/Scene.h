#pragma once

#include <vector>

#include "geometry/Ray.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleMesh.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

class Scene {
public:
    [[nodiscard]] MaterialId add_material(Material material);
    [[nodiscard]] const Material& material(MaterialId id) const;

    void add_sphere(const Sphere& sphere);
    void add_triangle(const Triangle& triangle);
    void add_triangle_mesh(const TriangleMesh& mesh);

    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept;
    [[nodiscard]] const std::vector<Sphere>& spheres() const noexcept;
    [[nodiscard]] const std::vector<Triangle>& triangles() const noexcept;
    [[nodiscard]] const std::vector<TriangleMesh>& triangle_meshes() const noexcept;

private:
    std::vector<Material> materials_;
    std::vector<Sphere> spheres_;
    std::vector<Triangle> triangles_;
    std::vector<TriangleMesh> triangle_meshes_;
};

}  // namespace pathtracer
