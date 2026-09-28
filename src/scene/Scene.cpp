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

void Scene::add_triangle(const Triangle& triangle) {
    if (triangle.material_id() >= materials_.size()) {
        throw std::invalid_argument("triangle references an unknown material");
    }
    triangles_.push_back(triangle);
}

void Scene::add_triangle_mesh(const TriangleMesh& mesh) {
    if (mesh.material_id() >= materials_.size()) {
        throw std::invalid_argument("triangle mesh references an unknown material");
    }
    triangle_meshes_.push_back(mesh);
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

    for (const Triangle& triangle : triangles_) {
        const HitRecord candidate = triangle.intersect(ray, t_min, t_max);
        if (candidate.hit) {
            closest_hit = candidate;
            t_max = candidate.t;
        }
    }

    for (const TriangleMesh& mesh : triangle_meshes_) {
        const HitRecord candidate = mesh.intersect(ray, t_min, t_max);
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

const std::vector<Triangle>& Scene::triangles() const noexcept {
    return triangles_;
}

const std::vector<TriangleMesh>& Scene::triangle_meshes() const noexcept {
    return triangle_meshes_;
}

}  // namespace pathtracer
