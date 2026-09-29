#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <variant>

#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "scene/Scene.h"

namespace {

bool approximately_equal(double lhs, double rhs, double tolerance = 1e-12) {
    return std::abs(lhs - rhs) <= tolerance;
}

}  // namespace

int main() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Scene;
    using pathtracer::Sphere;
    using pathtracer::Vec3;

    const Ray forward_ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}};
    constexpr double t_min = 0.001;
    const double t_max = std::numeric_limits<double>::infinity();

    const Scene empty_scene;
    assert(!empty_scene.intersect(forward_ray, t_min, t_max).hit);

    Scene scene;
    const auto red = scene.add_material(
        pathtracer::Lambertian{pathtracer::Color{0.8, 0.1, 0.1}});
    const auto blue = scene.add_material(
        pathtracer::Lambertian{pathtracer::Color{0.1, 0.2, 0.8}});
    scene.add_hittable(Sphere{Point3{0.0, 0.0, -3.0}, 0.5, red});
    scene.add_hittable(
        std::make_unique<Sphere>(Point3{0.0, 0.0, -1.0}, 0.5, blue));

    assert(scene.hittables().size() == 2);

    const auto closest_hit = scene.intersect(forward_ray, t_min, t_max);
    assert(closest_hit.hit);
    assert(approximately_equal(closest_hit.t, 0.5));
    assert(closest_hit.point == Point3(0.0, 0.0, -0.5));
    assert(closest_hit.material_id == blue);

    const auto& blue_material = std::get<pathtracer::Lambertian>(
        scene.material(blue));
    assert(blue_material.albedo == pathtracer::Color(0.1, 0.2, 0.8));

    const auto far_root = scene.intersect(forward_ray, 0.75, t_max);
    assert(far_root.hit);
    assert(approximately_equal(far_root.t, 1.5));

    assert(!scene.intersect(forward_ray, t_min, 0.5).hit);

    Scene reversed_scene;
    const auto shared_material = reversed_scene.add_material(
        pathtracer::Lambertian{pathtracer::Color{0.3, 0.4, 0.5}});
    reversed_scene.add_hittable(
        Sphere{Point3{0.0, 0.0, -1.0}, 0.5, shared_material});
    reversed_scene.add_hittable(
        Sphere{Point3{0.0, 0.0, -3.0}, 0.5, shared_material});
    assert(reversed_scene.hittables()[0]->material_id() == shared_material);
    assert(reversed_scene.hittables()[1]->material_id() == shared_material);

    const auto reversed_hit = reversed_scene.intersect(
        forward_ray, t_min, t_max);
    assert(reversed_hit.hit);
    assert(approximately_equal(reversed_hit.t, 0.5));
    assert(reversed_hit.material_id == shared_material);

    bool unknown_material_threw = false;
    try {
        reversed_scene.add_hittable(
            Sphere{Point3{}, 1.0, shared_material + 1});
    } catch (const std::invalid_argument&) {
        unknown_material_threw = true;
    }
    assert(unknown_material_threw);

    // Mixed geometry must still return the nearest hit and its material.
    scene.add_hittable(pathtracer::Triangle{
        Point3{-1.0, -1.0, -0.25}, Point3{1.0, -1.0, -0.25},
        Point3{0.0, 1.0, -0.25}, red});
    scene.add_hittable(pathtracer::Triangle{
        Point3{-1.0, -1.0, -4.0}, Point3{1.0, -1.0, -4.0},
        Point3{0.0, 1.0, -4.0}, blue});
    assert(scene.hittables().size() == 4);
    const auto triangle_hit = scene.intersect(forward_ray, t_min, t_max);
    assert(triangle_hit.hit && triangle_hit.t == 0.25);
    assert(triangle_hit.material_id == red);
    const auto sphere_hit = scene.intersect(forward_ray, 0.3, t_max);
    assert(sphere_hit.hit && sphere_hit.t == 0.5);
    assert(sphere_hit.material_id == blue);

    unknown_material_threw = false;
    try {
        scene.add_hittable(pathtracer::Triangle{
            Point3{}, Point3{1.0, 0.0, 0.0}, Point3{0.0, 1.0, 0.0},
            pathtracer::invalid_material_id});
    } catch (const std::invalid_argument&) {
        unknown_material_threw = true;
    }
    assert(unknown_material_threw);
    assert(scene.hittables().size() == 4);
}
