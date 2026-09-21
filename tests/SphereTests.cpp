#include <cassert>
#include <cmath>
#include <stdexcept>

#include "geometry/Sphere.h"

namespace {

bool approximately_equal(double lhs, double rhs, double tolerance = 1e-12) {
    return std::abs(lhs - rhs) <= tolerance;
}

}  // namespace

int main() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Sphere;
    using pathtracer::Vec3;

    const Sphere sphere{Point3{0.0, 0.0, -1.0}, 0.5};

    const auto outside_hit = sphere.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}});
    assert(outside_hit.hit);
    assert(approximately_equal(outside_hit.t, 0.5));
    assert(outside_hit.point == Point3(0.0, 0.0, -0.5));
    assert(outside_hit.normal == Vec3(0.0, 0.0, 1.0));
    assert(outside_hit.front_face);

    const auto miss = sphere.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}});
    assert(!miss.hit);

    const auto inside_hit = sphere.intersect(
        Ray{Point3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, 1.0}});
    assert(inside_hit.hit);
    assert(!inside_hit.front_face);
    assert(inside_hit.normal == Vec3(0.0, 0.0, -1.0));

    const auto zero_direction = sphere.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{}});
    assert(!zero_direction.hit);

    bool invalid_radius_threw = false;
    try {
        static_cast<void>(Sphere{Point3{}, 0.0});
    } catch (const std::invalid_argument&) {
        invalid_radius_threw = true;
    }
    assert(invalid_radius_threw);
}
