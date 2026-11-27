#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "geometry/Sphere.h"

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
    constexpr double t_min = 0.001;
    const double t_max = std::numeric_limits<double>::infinity();

    const auto outside_hit = sphere.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}},
        t_min, t_max);
    assert(outside_hit.hit);
    assert(approximately_equal(outside_hit.t, 0.5));
    assert(outside_hit.point == Point3(0.0, 0.0, -0.5));
    assert(outside_hit.normal == Vec3(0.0, 0.0, 1.0));
    assert(outside_hit.front_face);
    assert(outside_hit.material_id == material_id);
    assert(sphere.material_id() == material_id);

    const auto miss = sphere.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}},
        t_min, t_max);
    assert(!miss.hit);

    const auto inside_hit = sphere.intersect(
        Ray{Point3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, 1.0}},
        t_min, t_max);
    assert(inside_hit.hit);
    assert(!inside_hit.front_face);
    assert(inside_hit.normal == Vec3(0.0, 0.0, -1.0));

    const auto zero_direction = sphere.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{}}, t_min, t_max);
    assert(!zero_direction.hit);

    const Ray through_sphere{
        Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}};

    const auto far_root = sphere.intersect(through_sphere, 0.75, t_max);
    assert(far_root.hit);
    assert(approximately_equal(far_root.t, 1.5));
    assert(!far_root.front_face);

    assert(!sphere.intersect(through_sphere, t_min, 0.5).hit);

    const auto lower_bound_hit = sphere.intersect(through_sphere, 0.5, 1.5);
    assert(lower_bound_hit.hit);
    assert(approximately_equal(lower_bound_hit.t, 0.5));

    const Point3 surface_point{0.0, 0.0, -0.5};
    assert(!sphere.intersect(
        Ray{surface_point, Vec3{0.0, 0.0, 1.0}}, t_min, t_max).hit);

    const auto opposite_surface = sphere.intersect(
        Ray{surface_point, Vec3{0.0, 0.0, -1.0}}, t_min, t_max);
    assert(opposite_surface.hit);
    assert(approximately_equal(opposite_surface.t, 1.0));

    bool invalid_radius_threw = false;
    try {
        static_cast<void>(Sphere{Point3{}, 0.0, material_id});
    } catch (const std::invalid_argument&) {
        invalid_radius_threw = true;
    }
    assert(invalid_radius_threw);

    // Primitive interface: a sphere is one primitive with a center +- radius box.
    const pathtracer::Hittable& as_hittable = sphere;
    assert(as_hittable.primitive_count() == 1);
    const Sphere offset{Point3{1.0, 2.0, 3.0}, 0.5, material_id};
    const pathtracer::Aabb bounds = offset.primitive_bounds(0);
    assert((bounds.min == std::array<double, 3>{0.5, 1.5, 2.5}));
    assert((bounds.max == std::array<double, 3>{1.5, 2.5, 3.5}));

    for (const Ray& probe : {
             Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}},   // hit
             Ray{Point3{0.0, 0.0, -1.0}, Vec3{0.3, 0.1, 1.0}},   // from inside
             Ray{Point3{2.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}}}) { // miss
        assert(same_hit(as_hittable.intersect_primitive(0, probe, t_min, t_max),
                        sphere.intersect(probe, t_min, t_max)));
    }
}
