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

    // Call after the last add_hittable; adding an object discards the BVH.
    void build_bvh(std::uint32_t max_leaf_size = 4);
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

    [[nodiscard]] const std::vector<std::unique_ptr<Hittable>>& hittables() const noexcept;
    [[nodiscard]] std::size_t primitive_count() const noexcept;

private:
    std::vector<Material> materials_;
    std::vector<std::unique_ptr<Hittable>> hittables_;
    std::size_t primitive_count_{0};
    Bvh bvh_;
    bool has_bvh_{false};
};

}  // namespace pathtracer
