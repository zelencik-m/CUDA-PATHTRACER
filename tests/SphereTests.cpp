#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "geometry/Geometry.h"
#include "geometry/Sphere.h"
#include "scene/Scene.h"

namespace {

bool approximately_equal(double lhs, double rhs, double tolerance = 1e-12) {
    return std::abs(lhs - rhs) <= tolerance;
}

bool same_hit(const pathtracer::HitRecord& lhs, const pathtracer::HitRecord& rhs) {
    if (lhs.hit != rhs.hit) return false;
    if (!lhs.hit) return true;
    return lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
        && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id;
}

}  // namespace

int main() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Sphere;
    using pathtracer::Vec3;

    constexpr pathtracer::MaterialId material_id = 7;
    const Sphere sphere{Point3{0.0, 0.0, -1.0}, 0.5, material_id};
    // The distance-only test plus the record built for the final hit.
    const auto intersect = [&sphere](const Ray& ray, double t_min, double t_max) {
        const double t = pathtracer::intersect_sphere(sphere, ray, t_min, t_max);
        return t == pathtracer::no_hit ? pathtracer::HitRecord{}
                                       : pathtracer::sphere_hit_record(sphere, ray, t);
    };
    constexpr double t_min = 0.001;
    const double t_max = std::numeric_limits<double>::infinity();

    const auto outside_hit = intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}},
        t_min, t_max);
    assert(outside_hit.hit);
    assert(approximately_equal(outside_hit.t, 0.5));
    assert(outside_hit.point == Point3(0.0, 0.0, -0.5));
    assert(outside_hit.normal == Vec3(0.0, 0.0, 1.0));
    assert(outside_hit.front_face);
    assert(outside_hit.material_id == material_id);

    const auto miss = intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}},
        t_min, t_max);
    assert(!miss.hit);

    const auto inside_hit = intersect(
        Ray{Point3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, 1.0}},
        t_min, t_max);
    assert(inside_hit.hit);
    assert(!inside_hit.front_face);
    assert(inside_hit.normal == Vec3(0.0, 0.0, -1.0));

    const auto zero_direction = intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{}}, t_min, t_max);
    assert(!zero_direction.hit);

    const Ray through_sphere{
        Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}};

    const auto far_root = intersect(through_sphere, 0.75, t_max);
    assert(far_root.hit);
    assert(approximately_equal(far_root.t, 1.5));
    assert(!far_root.front_face);

    assert(!intersect(through_sphere, t_min, 0.5).hit);

    const auto lower_bound_hit = intersect(through_sphere, 0.5, 1.5);
    assert(lower_bound_hit.hit);
    assert(approximately_equal(lower_bound_hit.t, 0.5));

    const Point3 surface_point{0.0, 0.0, -0.5};
    assert(!intersect(
        Ray{surface_point, Vec3{0.0, 0.0, 1.0}}, t_min, t_max).hit);

    const auto opposite_surface = intersect(
        Ray{surface_point, Vec3{0.0, 0.0, -1.0}}, t_min, t_max);
    assert(opposite_surface.hit);
    assert(approximately_equal(opposite_surface.t, 1.0));

    // The scene validates the radius and leaves itself unchanged on error.
    pathtracer::Scene scene;
    const auto material = scene.add_material(pathtracer::Lambertian{pathtracer::Color{}});
    for (const double radius : {0.0, -1.0}) {
        bool invalid_radius_threw = false;
        try {
            scene.add_sphere(Point3{}, radius, material);
        } catch (const std::invalid_argument&) {
            invalid_radius_threw = true;
        }
        assert(invalid_radius_threw);
    }
    assert(scene.spheres().empty() && scene.object_count() == 0);

    // Bounds.
    const Sphere offset{Point3{1.0, 2.0, 3.0}, 0.5, material_id};
    const pathtracer::Aabb bounds = pathtracer::sphere_bounds(offset);
    assert((bounds.min == std::array<double, 3>{0.5, 1.5, 2.5}));
    assert((bounds.max == std::array<double, 3>{1.5, 2.5, 3.5}));

    // The BVH's switch dispatch matches the direct call.
    const pathtracer::GeometryView geometry{.spheres = {&sphere, 1}, .triangles = {}};
    const pathtracer::PrimitiveRef ref{pathtracer::PrimitiveKind::sphere, 0};
    assert((pathtracer::primitive_bounds(geometry, ref).min
            == pathtracer::sphere_bounds(sphere).min));
    for (const Ray& probe : {
             Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}},   // hit
             Ray{Point3{0.0, 0.0, -1.0}, Vec3{0.3, 0.1, 1.0}},   // from inside
             Ray{Point3{2.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}}}) { // miss
        const double t = pathtracer::intersect_primitive(geometry, ref, probe, t_min, t_max);
        const pathtracer::HitRecord expected = intersect(probe, t_min, t_max);
        assert(t == (expected.hit ? expected.t : pathtracer::no_hit));
        if (expected.hit) {
            assert(same_hit(pathtracer::make_hit_record(geometry, ref, probe, t), expected));
        }
    }
}
