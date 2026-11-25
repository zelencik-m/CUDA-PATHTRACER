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
    // A BVH built before this object would silently miss it. Fall back to
    // brute force, which is always correct, until build_bvh is called again.
    bvh_ = Bvh{};
    has_bvh_ = false;
}

void Scene::build_bvh(std::uint32_t max_leaf_size) {
    bvh_.build(hittables_, max_leaf_size);
    has_bvh_ = true;
}

bool Scene::has_bvh() const noexcept {
    return has_bvh_;
}

const Bvh& Scene::bvh() const noexcept {
    return bvh_;
}

HitRecord Scene::intersect(const Ray& ray, double t_min, double t_max) const noexcept {
    // Same branch for every ray of a render, so it is perfectly predicted.
    if (has_bvh_) {
        TraversalCounters unused;  // step 6: pass the render's counters through
        return bvh_.intersect(hittables_, ray, t_min, t_max, unused);
    }
    return intersect_brute_force(ray, t_min, t_max);
}

HitRecord Scene::intersect_brute_force(
    const Ray& ray, double t_min, double t_max) const noexcept {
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

std::size_t Scene::primitive_count() const noexcept {
    std::size_t count = 0;
    for (const auto& hittable : hittables_) {
        count += hittable->primitive_count();
    }
    return count;
}

}  // namespace pathtracer
