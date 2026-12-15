#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "accel/Bvh.h"
#include "geometry/Geometry.h"
#include "geometry/Mesh.h"
#include "geometry/Ray.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleTransform.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

// Owns materials and geometry. Geometry is stored as one flat array per
// primitive kind; meshes are copied into the triangle array face by face.
class Scene {
public:
    [[nodiscard]] MaterialId add_material(Material material);
    [[nodiscard]] const Material& material(MaterialId id) const;
    // All materials; a MaterialId is an index into this span.
    [[nodiscard]] std::span<const Material> materials() const noexcept;

    // Each add_* call is one object. They throw std::invalid_argument for
    // invalid geometry or an unknown material and then leave the scene
    // unchanged. Adding an object discards the BVH.
    void add_sphere(const Point3& center, double radius, MaterialId material_id);
    void add_triangle(const Point3& a, const Point3& b, const Point3& c,
                      MaterialId material_id);
    // Rejects non-finite vertices, out-of-range indices and degenerate faces.
    void add_mesh(const Mesh& mesh, MaterialId material_id);

    // Call after the last add_*.
    // threads > 1 builds subtrees near the root in parallel; same BVH.
    void build_bvh(std::uint32_t max_leaf_size = 4, int threads = 1);
    [[nodiscard]] bool has_bvh() const noexcept;
    [[nodiscard]] const Bvh& bvh() const noexcept;

    // Uses the BVH if built, otherwise brute force.
    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept;
    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max,
        TraversalCounters& counters) const noexcept;
    // Reference implementation for testing the BVH.
    [[nodiscard]] HitRecord intersect_brute_force(
        const Ray& ray, double t_min, double t_max) const noexcept;

    [[nodiscard]] std::span<const Sphere> spheres() const noexcept;
    [[nodiscard]] std::span<const Triangle> triangles() const noexcept;
    [[nodiscard]] GeometryView geometry() const noexcept;
    // Spheres, triangles and meshes added, each counted once.
    [[nodiscard]] std::size_t object_count() const noexcept;
    [[nodiscard]] std::size_t primitive_count() const noexcept;

private:
    void check_material(MaterialId material_id) const;
    // Appends to triangles_ and triangle_transforms_ together; on an exception
    // both are left unchanged.
    void append_triangles(std::span<const Triangle> triangles);
    void geometry_changed() noexcept;

    std::vector<Material> materials_;
    std::vector<Sphere> spheres_;
    std::vector<Triangle> triangles_;
    // Same order as triangles_.
    std::vector<TriangleTransform> triangle_transforms_;
    std::size_t object_count_{0};
    Bvh bvh_;
    bool has_bvh_{false};
};

}  // namespace pathtracer
