#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <variant>

#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleMesh.h"
#include "scene/Scene.h"

namespace {

bool approximately_equal(double lhs, double rhs, double tolerance = 1e-12) {
    return std::abs(lhs - rhs) <= tolerance;
}

bool same_hit(const pathtracer::HitRecord& lhs, const pathtracer::HitRecord& rhs) {
    if (lhs.hit != rhs.hit) {
        return false;
    }
    return !lhs.hit
        || (lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
            && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id);
}

// Scene::intersect must use the BVH once built, give the same answers as brute
// force, and stop using a BVH that no longer covers every object.
void test_bvh_dispatch() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Scene;
    using pathtracer::Sphere;
    using pathtracer::Vec3;
    constexpr double t_min = 0.001;
    const double infinity = std::numeric_limits<double>::infinity();
    const Ray forward_ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}};

    // Empty scene: building is allowed, and nothing is hit.
    Scene empty;
    assert(!empty.has_bvh());
    assert(empty.primitive_count() == 0);
    empty.build_bvh();
    assert(empty.has_bvh());
    assert(empty.bvh().nodes().empty());
    assert(!empty.intersect(forward_ray, t_min, infinity).hit);

    Scene scene;
    const auto red = scene.add_material(
        pathtracer::Lambertian{pathtracer::Color{0.8, 0.1, 0.1}});
    const auto blue = scene.add_material(
        pathtracer::Lambertian{pathtracer::Color{0.1, 0.2, 0.8}});
    scene.add_hittable(Sphere{Point3{0.0, 0.0, -3.0}, 0.5, red});
    scene.add_hittable(Sphere{Point3{1.5, 0.5, -4.0}, 1.0, blue});
    scene.add_hittable(Sphere{Point3{0.0, -1001.0, -3.0}, 1000.0, red});
    scene.add_hittable(pathtracer::Triangle{
        Point3{-2.0, -1.0, -5.0}, Point3{2.0, -1.0, -5.0}, Point3{0.0, 2.0, -5.0}, blue});
    // A 2x2 quad split into two faces, to the left of the camera.
    scene.add_hittable(pathtracer::TriangleMesh{
        {Point3{-3.0, -1.0, -2.0}, Point3{-1.0, -1.0, -2.0},
         Point3{-1.0, 1.0, -2.5}, Point3{-3.0, 1.0, -2.5}},
        {{0, 1, 2}, {0, 2, 3}},
        red});
    assert(scene.primitive_count() == 6);
    assert(!scene.has_bvh());

    scene.build_bvh(1);
    assert(scene.has_bvh());
    assert(scene.bvh().primitives().size() == 6);

    // A fan of rays from the camera covering every object and some misses.
    int hits = 0;
    for (int y = -20; y <= 20; ++y) {
        for (int x = -20; x <= 20; ++x) {
            const Ray ray{Point3{0.0, 0.0, 0.0}, Vec3{0.1 * x, 0.1 * y, -1.0}};
            for (const double t_max : {infinity, 3.0}) {
                const auto expected = scene.intersect_brute_force(ray, t_min, t_max);
                assert(same_hit(scene.intersect(ray, t_min, t_max), expected));
                hits += expected.hit ? 1 : 0;
            }
        }
    }
    assert(hits > 0);

    // Adding an object after the build discards the BVH: the stale tree does
    // not know about the new sphere in front of the camera and would miss it.
    scene.add_hittable(Sphere{Point3{0.0, 0.0, -1.0}, 0.25, blue});
    assert(!scene.has_bvh());
    const auto new_hit = scene.intersect(forward_ray, t_min, infinity);
    assert(new_hit.hit && new_hit.t == 0.75 && new_hit.material_id == blue);

    // Rebuilding includes it again.
    scene.build_bvh();
    assert(scene.has_bvh());
    assert(scene.bvh().primitives().size() == 7);
    assert(same_hit(scene.intersect(forward_ray, t_min, infinity), new_hit));
}

// The counting overload returns the same hit and adds (never resets) the
// work done: box and primitive tests with a BVH, every primitive without.
void test_traversal_counters() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Scene;
    using pathtracer::Sphere;
    using pathtracer::TraversalCounters;
    using pathtracer::Vec3;
    constexpr double t_min = 0.001;
    const double infinity = std::numeric_limits<double>::infinity();
    const Ray forward_ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}};
    const Ray up_ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}};

    Scene scene;
    const auto grey = scene.add_material(
        pathtracer::Lambertian{pathtracer::Color{0.5, 0.5, 0.5}});
    scene.add_hittable(Sphere{Point3{0.0, 0.0, -3.0}, 0.5, grey});
    assert(scene.primitive_count() == 1);
    scene.add_hittable(Sphere{Point3{2.0, 0.0, -3.0}, 0.5, grey});
    assert(scene.primitive_count() == 2);
    scene.add_hittable(pathtracer::TriangleMesh{
        {Point3{-1.0, -1.0, -5.0}, Point3{1.0, -1.0, -5.0},
         Point3{1.0, 1.0, -5.0}, Point3{-1.0, 1.0, -5.0}},
        {{0, 1, 2}, {0, 2, 3}},
        grey});
    assert(scene.primitive_count() == 4);

    // Brute force: every primitive, no boxes, accumulated across calls.
    TraversalCounters brute;
    assert(same_hit(scene.intersect(forward_ray, t_min, infinity, brute),
                    scene.intersect(forward_ray, t_min, infinity)));
    assert(brute.aabb_tests == 0 && brute.primitive_tests == 4);
    static_cast<void>(scene.intersect(up_ray, t_min, infinity, brute));
    assert(brute.aabb_tests == 0 && brute.primitive_tests == 8);

    scene.build_bvh(1);
    TraversalCounters counters;
    const auto hit = scene.intersect(forward_ray, t_min, infinity, counters);
    assert(same_hit(hit, scene.intersect_brute_force(forward_ray, t_min, infinity)));
    assert(hit.hit && hit.t == 2.5);
    assert(counters.aabb_tests > 1);
    assert(counters.primitive_tests >= 1 && counters.primitive_tests < 4);

    // A ray that misses the root box: exactly one box test, added on top.
    const TraversalCounters before = counters;
    assert(!scene.intersect(up_ray, t_min, infinity, counters).hit);
    assert(counters.aabb_tests == before.aabb_tests + 1);
    assert(counters.primitive_tests == before.primitive_tests);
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

    test_bvh_dispatch();
    test_traversal_counters();
}
