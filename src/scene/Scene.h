#pragma once

#include <concepts>
#include <memory>
#include <utility>
#include <vector>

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

    [[nodiscard]] HitRecord intersect(
        const Ray& ray, double t_min, double t_max) const noexcept;
    [[nodiscard]] const std::vector<std::unique_ptr<Hittable>>& hittables() const noexcept;

private:
    std::vector<Material> materials_;
    std::vector<std::unique_ptr<Hittable>> hittables_;
};

}  // namespace pathtracer
