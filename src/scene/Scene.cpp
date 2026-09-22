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

void Scene::add_sphere(const Sphere& sphere) {
    if (sphere.material_id() >= materials_.size()) {
        throw std::invalid_argument("sphere references an unknown material");
    }

    spheres_.push_back(sphere);
}

HitRecord Scene::intersect(const Ray& ray, double t_min, double t_max) const noexcept {
    HitRecord closest_hit;

    for (const Sphere& sphere : spheres_) {
        const HitRecord candidate = sphere.intersect(ray, t_min, t_max);
        if (candidate.hit) {
            closest_hit = candidate;
            t_max = candidate.t;
        }
    }

    return closest_hit;
}

const std::vector<Sphere>& Scene::spheres() const noexcept {
    return spheres_;
}

}  // namespace pathtracer
