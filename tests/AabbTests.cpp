#include <cassert>
#include <limits>

#include "geometry/Aabb.h"
#include "geometry/Ray.h"

namespace {

using pathtracer::Aabb;
using pathtracer::Point3;
using pathtracer::Ray;
using pathtracer::RayInv;
using pathtracer::Vec3;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double t_min = 0.001;

Aabb box(const Point3& a, const Point3& b) {
    Aabb result;
    result.expand(a);
    result.expand(b);
    return result;
}

// Entry distance for a ray against a box over [t_min, t_max).
double entry(const Aabb& bounds, const Point3& origin, const Vec3& direction,
             double t_max = inf) {
    return pathtracer::intersect_aabb(
        bounds, RayInv{Ray{origin, direction}}, t_min, t_max);
}

bool hits(const Aabb& bounds, const Point3& origin, const Vec3& direction,
          double t_max = inf) {
    return entry(bounds, origin, direction, t_max) != inf;
}

void test_construction() {
    const Aabb empty;
    assert(empty.empty());
    assert(empty.surface_area() == 0.0);
    assert(empty.extent(0) == 0.0);

    Aabb point_box;
    point_box.expand(Point3{1.0, 2.0, 3.0});
    assert(!point_box.empty());
    assert(point_box.surface_area() == 0.0);
    assert(point_box.centroid() == Point3(1.0, 2.0, 3.0));

    // 1 x 2 x 3 box: area 2 * (1*2 + 2*3 + 3*1) = 22.
    const Aabb b = box(Point3{1.0, 3.0, -1.0}, Point3{0.0, 1.0, 2.0});
    assert((b.min == std::array<double, 3>{0.0, 1.0, -1.0}));
    assert((b.max == std::array<double, 3>{1.0, 3.0, 2.0}));
    assert(b.extent(0) == 1.0 && b.extent(1) == 2.0 && b.extent(2) == 3.0);
    assert(b.longest_axis() == 2);
    assert(b.surface_area() == 22.0);
    assert(b.centroid() == Point3(0.5, 2.0, 0.5));

    // Ties go to the lower axis.
    assert(box(Point3{0, 0, 0}, Point3{2, 2, 1}).longest_axis() == 0);
}

void test_union_and_contains() {
    const Aabb a = box(Point3{0, 0, 0}, Point3{1, 1, 1});
    const Aabb b = box(Point3{2, -1, 0.5}, Point3{3, 0.5, 0.75});

    Aabb u = a;
    u.expand(b);
    assert((u.min == std::array<double, 3>{0.0, -1.0, 0.0}));
    assert((u.max == std::array<double, 3>{3.0, 1.0, 1.0}));
    assert(u.contains(a) && u.contains(b));
    assert(!a.contains(u));

    // Expanding by an empty box changes nothing; an empty box is contained everywhere.
    Aabb unchanged = a;
    unchanged.expand(Aabb{});
    assert(unchanged.min == a.min && unchanged.max == a.max);
    assert(a.contains(Aabb{}));
}

void test_basic_hits_and_misses() {
    const Aabb unit = box(Point3{-1, -1, -1}, Point3{1, 1, 1});

    // Straight through the center: enters the z = 1 face at t = 4.
    assert(entry(unit, Point3{0, 0, 5}, Vec3{0, 0, -1}) == 4.0);
    // Beside the box.
    assert(!hits(unit, Point3{3, 0, 5}, Vec3{0, 0, -1}));
    // Box behind the ray.
    assert(!hits(unit, Point3{0, 0, 5}, Vec3{0, 0, 1}));
    // Starting inside: the entry is clipped to t_min.
    assert(entry(unit, Point3{0, 0, 0}, Vec3{0.3, -0.2, 1}) == t_min);
    // Negative components on all axes.
    assert(entry(unit, Point3{5, 5, 5}, Vec3{-1, -1, -1}) == 4.0);
    // Unnormalized direction: t is in units of the direction, like primitive t.
    assert(entry(unit, Point3{0, 0, 5}, Vec3{0, 0, -2}) == 2.0);
    // Oblique miss that passes every single slab but never all three at once.
    assert(!hits(unit, Point3{-3, 0, 0.5}, Vec3{1, 1, 0}));
}

void test_t_max_clipping() {
    const Aabb unit = box(Point3{-1, -1, -1}, Point3{1, 1, 1});
    const Point3 origin{0, 0, 5};
    const Vec3 down{0, 0, -1};

    // A closer hit at t = 3.5 already exists: the box (entered at 4) is skipped.
    assert(!hits(unit, origin, down, 3.5));
    assert(entry(unit, origin, down, 4.5) == 4.0);
    // Touching exactly at t_max still counts (inclusive comparison).
    assert(entry(unit, origin, down, 4.0) == 4.0);
}

void test_axis_parallel_rays() {
    const Aabb unit = box(Point3{-1, -1, -1}, Point3{1, 1, 1});

    // x and y components are zero: inv_dir = inf, the slab is all-or-nothing.
    assert(hits(unit, Point3{0.5, -0.5, 5}, Vec3{0, 0, -1}));
    assert(!hits(unit, Point3{2.0, 0.0, 5}, Vec3{0, 0, -1}));
    assert(!hits(unit, Point3{0.0, -2.0, 5}, Vec3{0, 0, -1}));
    // Negative zero gives inv_dir = -inf and must behave the same.
    assert(hits(unit, Point3{0.5, -0.5, 5}, Vec3{-0.0, -0.0, -1}));
    assert(!hits(unit, Point3{2.0, 0.0, 5}, Vec3{-0.0, -0.0, -1}));
}

void test_origin_on_slab_plane() {
    // Origin exactly on a box plane with a zero direction component gives
    // 0 * inf = NaN. The ray grazes the face, so it must count as a hit.
    const Aabb unit = box(Point3{-1, -1, -1}, Point3{1, 1, 1});
    for (const double x : {-1.0, 1.0}) {
        for (const double dx : {0.0, -0.0}) {
            assert(entry(unit, Point3{x, 0, 5}, Vec3{dx, 0, -1}) == 4.0);
        }
    }
    // Same on an edge (two axes on planes at once).
    assert(entry(unit, Point3{1, -1, 5}, Vec3{0, -0.0, -1}) == 4.0);
}

void test_flat_box() {
    // Zero thickness in y, like the bounds of an axis-aligned ground triangle.
    const Aabb flat = box(Point3{-1, 0, -1}, Point3{1, 0, 1});

    assert(entry(flat, Point3{0, 5, 0}, Vec3{0, -1, 0}) == 5.0);
    assert(entry(flat, Point3{0, 1, 0}, Vec3{0.3, -1, 0.2}) == 1.0);
    assert(!hits(flat, Point3{3, 1, 0}, Vec3{0, -1, 0}));
    // A ray lying in the plane of the flat box is a conservative hit.
    assert(entry(flat, Point3{-5, 0, 0}, Vec3{1, 0, 0}) == 4.0);
}

void test_empty_box_never_hit() {
    const Aabb empty;
    assert(!hits(empty, Point3{0, 0, 0}, Vec3{0, 0, -1}));
    assert(!hits(empty, Point3{0, 0, 0}, Vec3{1, 1, 1}));
}

}  // namespace

int main() {
    test_construction();
    test_union_and_contains();
    test_basic_hits_and_misses();
    test_t_max_clipping();
    test_axis_parallel_rays();
    test_origin_on_slab_plane();
    test_flat_box();
    test_empty_box_never_hit();
}
