#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "accel/Bvh.h"
#include "geometry/Hittable.h"
#include "geometry/Ray.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

class Scene {
public:
    [[nodiscard]] MaterialId add_material(Material material);
    [[nodiscard]] const Material& material(MaterialId id) const;

    void add_hittable(std::unique_ptr<Hittable> hittable);

    template <std::derived_from<Hittable> HittableType>
    void add_hittable(HittableType hittable) {
        std::unique_ptr<Hittable> owned_hittable =
            std::make_unique<HittableType>(std::move(hittable));
        add_hittable(std::move(owned_hittable));
    }

    // Builds a BVH over every current object. Call after the last
    // add_hittable: adding an object afterwards discards the BVH.
    void build_bvh(std::uint32_t max_leaf_size = 4);
    [[nodiscard]] bool has_bvh() const noexcept;
    [[nodiscard]] const Bvh& bvh() const noexcept;

    // Closest hit: through the BVH if one is built, otherwise brute force.
    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept;
    // Same, and adds the box and primitive tests performed to counters.
    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max,
        TraversalCounters& counters) const noexcept;
    // Tests every object. Kept as the correctness reference for the BVH.
    [[nodiscard]] HitRecord intersect_brute_force(
        const Ray& ray, double t_min, double t_max) const noexcept;

    [[nodiscard]] const std::vector<std::unique_ptr<Hittable>>& hittables() const noexcept;
    // Spheres and triangles count 1, a mesh counts one per face. Cached, since
    // brute-force intersection adds it to the counters for every ray.
    [[nodiscard]] std::size_t primitive_count() const noexcept;

private:
    std::vector<Material> materials_;
    std::vector<std::unique_ptr<Hittable>> hittables_;
    std::size_t primitive_count_{0};
    Bvh bvh_;
    // Separate flag: an empty scene's BVH has no nodes either, so the node
    // count cannot tell "not built" from "built over nothing".
    bool has_bvh_{false};
};

}  // namespace pathtracer
