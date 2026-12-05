#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "geometry/Geometry.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleTransform.h"

namespace {

// Reference: two-sided Moller-Trumbore on the vertices (the renderer's test
// before note 009). Hit distance in [t_min, t_max), or no_hit.
double reference_intersect(const pathtracer::Triangle& triangle, const pathtracer::Ray& ray,
                           double t_min, double t_max) {
    using namespace pathtracer;
    const Vec3 edge1 = triangle.b - triangle.a;
    const Vec3 edge2 = triangle.c - triangle.a;
    const Vec3 p = cross(ray.direction(), edge2);
    const double determinant = dot(edge1, p);
    if (determinant == 0.0 || !std::isfinite(determinant)) {
        return no_hit;
    }
    const Vec3 offset = ray.origin() - triangle.a;
    const double u = dot(offset, p) / determinant;
    if (!(u >= 0.0 && u <= 1.0)) {
        return no_hit;
    }
    const Vec3 q = cross(offset, edge1);
    const double v = dot(ray.direction(), q) / determinant;
    if (!(v >= 0.0 && u + v <= 1.0)) {
        return no_hit;
    }
    const double t = dot(edge2, q) / determinant;
    if (!std::isfinite(t) || !(t >= t_min && t < t_max)) {
        return no_hit;
    }
    return t;
}

// What the renderer does: the distance-only test on the precomputed data,
// then the record built from the triangle for the final hit.
pathtracer::HitRecord intersect(const pathtracer::Triangle& triangle, const pathtracer::Ray& ray,
                                double t_min, double t_max) {
    const double t = pathtracer::intersect_triangle(
        pathtracer::make_triangle_transform(triangle), ray, t_min, t_max);
    return t == pathtracer::no_hit ? pathtracer::HitRecord{}
                                   : pathtracer::triangle_hit_record(triangle, ray, t);
}

// Random triangles and rays: the transform test agrees with the reference
// Moller-Trumbore, except for rays within rounding distance of an edge or of
// t_max, and then only on whether the ray hits.
void test_matches_reference() {
    using namespace pathtracer;
    std::mt19937 rng{99};
    std::uniform_real_distribution<double> coordinate(-10.0, 10.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const double infinity = std::numeric_limits<double>::infinity();
    int hits = 0;
    int edge_disagreements = 0;
    constexpr int trials = 200'000;
    for (int i = 0; i < trials; ++i) {
        const Point3 a{coordinate(rng), coordinate(rng), coordinate(rng)};
        const Point3 b = a + Vec3{coordinate(rng), coordinate(rng), coordinate(rng)} * 0.2;
        const Point3 c = a + Vec3{coordinate(rng), coordinate(rng), coordinate(rng)} * 0.2;
        const Triangle triangle = make_triangle(a, b, c, 0);
        // Aim at a random point of the triangle's plane near it, half of
        // them outside, so both hits and misses are tested.
        const double u = 1.6 * unit(rng) - 0.3;
        const double v = 1.6 * unit(rng) - 0.3;
        const Point3 target = a + u * (b - a) + v * (c - a);
        const Point3 origin{coordinate(rng), coordinate(rng), coordinate(rng)};
        const Ray ray{origin, (target - origin) * (0.1 + 3.0 * unit(rng))};
        const double t_max = unit(rng) < 0.8 ? infinity : 1.0 / (0.1 + 3.0 * unit(rng));

        const double reference = reference_intersect(triangle, ray, 0.0, t_max);
        const double tested = intersect_triangle(make_triangle_transform(triangle), ray, 0.0, t_max);
        if ((reference == no_hit) != (tested == no_hit)) {
            // Only allowed on an edge or at the t_max boundary.
            const double edge_distance = std::min({std::abs(u), std::abs(v), std::abs(1.0 - u - v)});
            const double t_hit = reference != no_hit ? reference : tested;
            assert(edge_distance < 1e-9 || std::abs(t_hit - t_max) <= 1e-9 * t_max);
            ++edge_disagreements;
            continue;
        }
        if (reference != no_hit) {
            ++hits;
            assert(std::abs(tested - reference) <= 1e-9 * reference);
        }
    }
    std::cout << "transform vs Moller-Trumbore: " << hits << "/" << trials
              << " hits, " << edge_disagreements << " edge disagreements\n";
    assert(hits > trials / 10);
    assert(edge_disagreements < trials / 10'000);
}

bool same_hit(const pathtracer::HitRecord& lhs, const pathtracer::HitRecord& rhs) {
    if (lhs.hit != rhs.hit) return false;
    if (!lhs.hit) return true;
    return lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
        && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id;
}

bool same_box(const pathtracer::Aabb& lhs, const pathtracer::Aabb& rhs) {
    return lhs.min == rhs.min && lhs.max == rhs.max;
}

}  // namespace

int main() {
    using namespace pathtracer;
    constexpr MaterialId material = 7;
    const double infinity = std::numeric_limits<double>::infinity();
    const Point3 a{0.0, 0.0, -2.0};
    const Point3 b{2.0, 0.0, -2.0};
    const Point3 c{0.0, 2.0, -2.0};
    const Triangle triangle = make_triangle(a, b, c, material);
    const Ray ray{Point3{0.5, 0.5, 0.0}, Vec3{0.0, 0.0, -2.0}};
    const auto hit = intersect(triangle, ray, 0.0, infinity);
    assert(hit.hit);
    assert(hit.t == 1.0); // Ray directions need not be normalized.
    assert(hit.point == Point3(0.5, 0.5, -2.0));
    assert(hit.normal == Vec3(0.0, 0.0, 1.0));
    assert(hit.front_face);
    assert(hit.material_id == material);
    assert(triangle.material_id == material);

    for (const Point3 origin : {Point3{-0.1, 0.5, 0.0},
                                Point3{0.5, -0.1, 0.0},
                                Point3{1.5, 1.5, 0.0}}) {
        assert(!intersect(triangle, Ray{origin, ray.direction()}, 0.0, infinity).hit);
    }
    for (const Ray parallel : {
             Ray{Point3{0.5, 0.5, 0.0}, Vec3{1.0, 0.0, 0.0}},
             Ray{Point3{0.5, 0.5, -2.0}, Vec3{1.0, 0.0, 0.0}},
             Ray{ray.origin(), Vec3{}}}) {
        assert(!intersect(triangle, parallel, 0.0, infinity).hit);
    }

    const auto back = intersect(triangle,
        Ray{Point3{0.5, 0.5, -4.0}, Vec3{0.0, 0.0, 2.0}}, 0.0, infinity);
    assert(back.hit && !back.front_face);
    assert(back.t == 1.0);
    assert(back.normal == Vec3(0.0, 0.0, -1.0));
    const Triangle reversed = make_triangle(a, c, b, material);
    const auto reversed_hit = intersect(reversed, ray, 0.0, infinity);
    assert(reversed_hit.hit && !reversed_hit.front_face);
    assert(reversed_hit.normal == hit.normal);

    assert(intersect(triangle, ray, 1.0, 2.0).hit);
    assert(!intersect(triangle, ray, 0.0, 1.0).hit);
    assert(!intersect(triangle, ray, 1.01, infinity).hit);
    assert(!intersect(triangle, ray, 1.0, 1.0).hit);
    assert(!intersect(triangle, ray, 2.0, 1.0).hit);
    assert(!intersect(triangle,
        Ray{ray.origin(), -ray.direction()}, 0.0, infinity).hit);

    // Two triangles forming a square include their common diagonal and vertices.
    const Triangle adjacent = make_triangle(b, Point3{2.0, 2.0, -2.0}, c, material);
    for (const Point3 point : {b, Point3{1.0, 1.0, -2.0}, c}) {
        for (const double side : {-1.0, 1.0}) {
            const Ray edge_ray{point + Vec3{0.0, 0.0, side}, Vec3{0.0, 0.0, -side}};
            assert(intersect(triangle, edge_ray, 0.0, infinity).hit);
            assert(intersect(adjacent, edge_ray, 0.0, infinity).hit);
        }
    }
    for (const Point3 point : {a, Point3{1.0, 0.0, -2.0}, Point3{0.0, 1.0, -2.0}}) {
        assert(intersect(triangle,
            Ray{point + Vec3{0.0, 0.0, 1.0}, Vec3{0.0, 0.0, -1.0}}, 0.0, infinity).hit);
    }

    // A tilted triangle checks the full 3D solve and normalized flat normal.
    const Triangle tilted = make_triangle(Point3{1.0, 2.0, 3.0}, Point3{3.0, 2.0, 3.0},
                          Point3{1.0, 4.0, 5.0}, material);
    const auto tilted_hit = intersect(tilted,
        Ray{Point3{1.5, 0.5, 5.5}, Vec3{0.0, 1.0, -1.0}}, 0.0, infinity);
    assert(tilted_hit.hit && tilted_hit.front_face);
    assert(tilted_hit.t == 2.0);
    assert(tilted_hit.point == Point3(1.5, 2.5, 3.5));
    assert(std::abs(tilted_hit.normal.length() - 1.0) < 1e-12);
    assert(std::abs(dot(tilted_hit.normal, Vec3{0.0, 2.0, 2.0})) < 1e-12);

    // Small geometry and near-parallel directions must not hit a fixed epsilon cutoff.
    const Triangle tiny = make_triangle(Point3{}, Point3{1e-8, 0.0, 0.0}, Point3{0.0, 1e-8, 0.0}, material);
    assert(intersect(tiny,
        Ray{Point3{2e-9, 2e-9, 1.0}, Vec3{0.0, 0.0, -1.0}}, 0.0, infinity).hit);
    assert(intersect(triangle,
        Ray{Point3{0.0, 0.5, -2.0 + 1e-12}, Vec3{1.0, 0.0, -1e-12}}, 0.0, infinity).hit);

    for (const Point3 third : {a, b, Point3{4.0, 0.0, -2.0}}) {
        bool threw = false;
        try {
            static_cast<void>(make_triangle(a, b, third, material));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // Bounds, and the BVH's switch dispatch.
    const TriangleTransform transform = make_triangle_transform(triangle);
    const GeometryView geometry{
        .spheres = {}, .triangles = {&triangle, 1}, .triangle_transforms = {&transform, 1}};
    const PrimitiveRef ref{PrimitiveKind::triangle, 0};
    const Aabb bounds = triangle_bounds(triangle);
    assert(same_box(primitive_bounds(geometry, ref), bounds));
    assert((bounds.min == std::array<double, 3>{0.0, 0.0, -2.0}));
    assert((bounds.max == std::array<double, 3>{2.0, 2.0, -2.0}));
    // Axis-aligned triangle: flat box.
    assert(!bounds.empty() && bounds.extent(2) == 0.0);

    for (const Ray& probe : {
             Ray{Point3{0.5, 0.5, 0.0}, Vec3{0.0, 0.0, -1.0}},    // front hit
             Ray{Point3{0.5, 0.5, -4.0}, Vec3{0.0, 0.0, 1.0}},    // back hit
             Ray{Point3{3.0, 3.0, 0.0}, Vec3{0.0, 0.0, -1.0}}}) { // miss
        const double t = intersect_primitive(geometry, ref, probe, 0.0, infinity);
        const HitRecord expected = intersect(triangle, probe, 0.0, infinity);
        assert(t == (expected.hit ? expected.t : no_hit));
        if (expected.hit) {
            assert(same_hit(make_hit_record(geometry, ref, probe, t), expected));
        }
    }

    test_matches_reference();
}
