#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "geometry/Hittable.h"

namespace pathtracer {

class TriangleMesh : public Hittable {
public:
    using Face = std::array<std::size_t, 3>;

    // Geometry is copied into the mesh and remains immutable after construction.
    TriangleMesh(std::vector<Point3> vertices, std::vector<Face> faces,
                 MaterialId material_id);

    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept override;
    [[nodiscard]] MaterialId material_id() const noexcept override;
    // One primitive per face.
    [[nodiscard]] std::size_t primitive_count() const noexcept override;
    [[nodiscard]] Aabb primitive_bounds(std::size_t index) const noexcept override;
    [[nodiscard]] HitRecord intersect_primitive(
        std::size_t index, const Ray& ray, double t_min, double t_max) const noexcept override;
    [[nodiscard]] const std::vector<Point3>& vertices() const noexcept;
    [[nodiscard]] const std::vector<Face>& faces() const noexcept;

private:
    // Single source of truth for one face, shared by intersect() (brute force)
    // and intersect_primitive() (BVH), so both paths run identical code.
    [[nodiscard]] HitRecord intersect_face(
        std::size_t index, const Ray& ray, double t_min, double t_max) const noexcept;

    std::vector<Point3> vertices_;
    std::vector<Face> faces_;
    std::vector<Vec3> face_normals_;
    MaterialId material_id_;
};

}  // namespace pathtracer
