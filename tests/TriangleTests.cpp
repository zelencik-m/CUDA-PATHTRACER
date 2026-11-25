#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "geometry/Triangle.h"

namespace {

bool same_hit(const pathtracer::HitRecord& lhs, const pathtracer::HitRecord& rhs) {
    if (lhs.hit != rhs.hit) return false;
    if (!lhs.hit) return true;
    return lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
        && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id;
}

}  // namespace

int main() {
    using namespace pathtracer;
    constexpr MaterialId material = 7;
    const double infinity = std::numeric_limits<double>::infinity();
    const Point3 a{0.0, 0.0, -2.0};
    const Point3 b{2.0, 0.0, -2.0};
    const Point3 c{0.0, 2.0, -2.0};
    const Triangle triangle{a, b, c, material};
    const Ray ray{Point3{0.5, 0.5, 0.0}, Vec3{0.0, 0.0, -2.0}};
    const Hittable& hittable = triangle;
    const auto hit = hittable.intersect(ray, 0.0, infinity);
    assert(hit.hit);
    assert(hit.t == 1.0); // Ray directions need not be normalized.
    assert(hit.point == Point3(0.5, 0.5, -2.0));
    assert(hit.normal == Vec3(0.0, 0.0, 1.0));
    assert(hit.front_face);
    assert(hit.material_id == material);
    assert(triangle.material_id() == material);

    for (const Point3 origin : {Point3{-0.1, 0.5, 0.0},
                                Point3{0.5, -0.1, 0.0},
                                Point3{1.5, 1.5, 0.0}}) {
        assert(!triangle.intersect(Ray{origin, ray.direction()}, 0.0, infinity).hit);
    }
    for (const Ray parallel : {
             Ray{Point3{0.5, 0.5, 0.0}, Vec3{1.0, 0.0, 0.0}},
             Ray{Point3{0.5, 0.5, -2.0}, Vec3{1.0, 0.0, 0.0}},
             Ray{ray.origin(), Vec3{}}}) {
        assert(!triangle.intersect(parallel, 0.0, infinity).hit);
    }

    const auto back = triangle.intersect(
        Ray{Point3{0.5, 0.5, -4.0}, Vec3{0.0, 0.0, 2.0}}, 0.0, infinity);
    assert(back.hit && !back.front_face);
    assert(back.t == 1.0);
    assert(back.normal == Vec3(0.0, 0.0, -1.0));
    const Triangle reversed{a, c, b, material};
    const auto reversed_hit = reversed.intersect(ray, 0.0, infinity);
    assert(reversed_hit.hit && !reversed_hit.front_face);
    assert(reversed_hit.normal == hit.normal);

    assert(triangle.intersect(ray, 1.0, 2.0).hit);
    assert(!triangle.intersect(ray, 0.0, 1.0).hit);
    assert(!triangle.intersect(ray, 1.01, infinity).hit);
    assert(!triangle.intersect(ray, 1.0, 1.0).hit);
    assert(!triangle.intersect(ray, 2.0, 1.0).hit);
    assert(!triangle.intersect(
        Ray{ray.origin(), -ray.direction()}, 0.0, infinity).hit);

    // Two triangles forming a square include their common diagonal and vertices.
    const Triangle adjacent{b, Point3{2.0, 2.0, -2.0}, c, material};
    for (const Point3 point : {b, Point3{1.0, 1.0, -2.0}, c}) {
        for (const double side : {-1.0, 1.0}) {
            const Ray edge_ray{point + Vec3{0.0, 0.0, side}, Vec3{0.0, 0.0, -side}};
            assert(triangle.intersect(edge_ray, 0.0, infinity).hit);
            assert(adjacent.intersect(edge_ray, 0.0, infinity).hit);
        }
    }
    for (const Point3 point : {a, Point3{1.0, 0.0, -2.0}, Point3{0.0, 1.0, -2.0}}) {
        assert(triangle.intersect(
            Ray{point + Vec3{0.0, 0.0, 1.0}, Vec3{0.0, 0.0, -1.0}}, 0.0, infinity).hit);
    }

    // A tilted triangle checks the full 3D solve and normalized flat normal.
    const Triangle tilted{Point3{1.0, 2.0, 3.0}, Point3{3.0, 2.0, 3.0},
                          Point3{1.0, 4.0, 5.0}, material};
    const auto tilted_hit = tilted.intersect(
        Ray{Point3{1.5, 0.5, 5.5}, Vec3{0.0, 1.0, -1.0}}, 0.0, infinity);
    assert(tilted_hit.hit && tilted_hit.front_face);
    assert(tilted_hit.t == 2.0);
    assert(tilted_hit.point == Point3(1.5, 2.5, 3.5));
    assert(std::abs(tilted_hit.normal.length() - 1.0) < 1e-12);
    assert(std::abs(dot(tilted_hit.normal, Vec3{0.0, 2.0, 2.0})) < 1e-12);

    // Small geometry and near-parallel directions must not hit a fixed epsilon cutoff.
    const Triangle tiny{Point3{}, Point3{1e-8, 0.0, 0.0}, Point3{0.0, 1e-8, 0.0}, material};
    assert(tiny.intersect(
        Ray{Point3{2e-9, 2e-9, 1.0}, Vec3{0.0, 0.0, -1.0}}, 0.0, infinity).hit);
    assert(triangle.intersect(
        Ray{Point3{0.0, 0.5, -2.0 + 1e-12}, Vec3{1.0, 0.0, -1e-12}}, 0.0, infinity).hit);

    for (const Point3 third : {a, b, Point3{4.0, 0.0, -2.0}}) {
        bool threw = false;
        try {
            static_cast<void>(Triangle{a, b, third, material});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // Primitive interface: one primitive, bounds = min/max of the vertices.
    const Hittable& as_hittable = triangle;
    assert(as_hittable.primitive_count() == 1);
    const Aabb bounds = as_hittable.primitive_bounds(0);
    assert((bounds.min == std::array<double, 3>{0.0, 0.0, -2.0}));
    assert((bounds.max == std::array<double, 3>{2.0, 2.0, -2.0}));
    // Axis-aligned triangle: flat but not empty box.
    assert(!bounds.empty() && bounds.extent(2) == 0.0);

    for (const Ray& probe : {
             Ray{Point3{0.5, 0.5, 0.0}, Vec3{0.0, 0.0, -1.0}},    // front hit
             Ray{Point3{0.5, 0.5, -4.0}, Vec3{0.0, 0.0, 1.0}},    // back hit
             Ray{Point3{3.0, 3.0, 0.0}, Vec3{0.0, 0.0, -1.0}}}) { // miss
        assert(same_hit(as_hittable.intersect_primitive(0, probe, 0.0, infinity),
                        triangle.intersect(probe, 0.0, infinity)));
    }
}
