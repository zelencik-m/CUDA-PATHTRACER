#include "scene/Scene.h"

#include <limits>

namespace pathtracer {

void Scene::add_sphere(const Sphere& sphere) {
    spheres_.push_back(sphere);
}

HitRecord Scene::intersect(const Ray& ray) const noexcept {
    HitRecord closest_hit;
    double closest_distance = std::numeric_limits<double>::infinity();

    for (const Sphere& sphere : spheres_) {
        const HitRecord candidate = sphere.intersect(ray);
        if (candidate.hit && candidate.t < closest_distance) {
            closest_distance = candidate.t;
            closest_hit = candidate;
        }
    }

    return closest_hit;
}

const std::vector<Sphere>& Scene::spheres() const noexcept {
    return spheres_;
}

}  // namespace pathtracer
