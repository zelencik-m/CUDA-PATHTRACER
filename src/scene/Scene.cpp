#include "scene/Scene.h"

#include <stdexcept>
#include <utility>

namespace pathtracer {

MaterialId Scene::add_material(Material material) {
    materials_.push_back(std::move(material));
    return materials_.size() - 1;
}

const Material& Scene::material(MaterialId id) const {
    return materials_.at(id);
}

void Scene::add_hittable(std::unique_ptr<Hittable> hittable) {
    if (!hittable) {
        throw std::invalid_argument("cannot add a null hittable");
    }
    if (hittable->material_id() >= materials_.size()) {
        throw std::invalid_argument("hittable references an unknown material");
    }
    hittables_.push_back(std::move(hittable));
}

HitRecord Scene::intersect(const Ray& ray, double t_min, double t_max) const noexcept {
    HitRecord closest_hit;

    for (const auto& hittable : hittables_) {
        const HitRecord candidate = hittable->intersect(ray, t_min, t_max);
        if (candidate.hit) {
            closest_hit = candidate;
            t_max = candidate.t;
        }
    }

    return closest_hit;
}

const std::vector<std::unique_ptr<Hittable>>& Scene::hittables() const noexcept {
    return hittables_;
}

}  // namespace pathtracer
