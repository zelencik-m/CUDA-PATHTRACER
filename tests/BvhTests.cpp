#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "accel/Bvh.h"
#include "geometry/Geometry.h"
#include "scene/Scene.h"

namespace {

using namespace pathtracer;
// Flat primitive arrays, like the ones a Scene owns.
struct Objects {
    std::vector<Sphere> spheres;
    std::vector<Triangle> triangles;
    std::vector<TriangleTransform> triangle_transforms;

    void add(const Triangle& triangle) {
        triangles.push_back(triangle);
        triangle_transforms.push_back(make_triangle_transform(triangle));
    }
    [[nodiscard]] GeometryView view() const {
        return {.spheres = spheres, .triangles = triangles, .triangle_transforms = triangle_transforms};
    }
    [[nodiscard]] std::size_t size() const { return spheres.size() + triangles.size(); }
};

constexpr MaterialId material = 0;

// Grid in the y = 0 plane, 2 * size^2 faces.
Mesh grid_mesh(int size, double spacing) {
    std::vector<Point3> vertices;
    for (int z = 0; z <= size; ++z) {
        for (int x = 0; x <= size; ++x) {
            vertices.emplace_back(x * spacing, 0.0, z * spacing);
        }
    }
    std::vector<Mesh::Face> faces;
    const auto vertex = [size](int x, int z) {
        return static_cast<std::size_t>(z * (size + 1) + x);
    };
    for (int z = 0; z < size; ++z) {
        for (int x = 0; x < size; ++x) {
            faces.push_back({vertex(x, z), vertex(x + 1, z), vertex(x + 1, z + 1)});
            faces.push_back({vertex(x, z), vertex(x + 1, z + 1), vertex(x, z + 1)});
        }
    }
    return Mesh{.vertices = std::move(vertices), .faces = std::move(faces)};
}

// Random spheres, triangles (some axis-aligned) and one grid mesh.
Objects random_scene(std::mt19937& rng, int spheres, int triangles, int grid_size,
                     MaterialId even = material, MaterialId odd = material) {
    std::uniform_real_distribution<double> position(-10.0, 10.0);
    std::uniform_real_distribution<double> radius(0.05, 2.0);
    std::uniform_real_distribution<double> offset(-1.0, 1.0);

    Objects objects;
    for (int i = 0; i < spheres; ++i) {
        objects.spheres.push_back(Sphere{
            Point3{position(rng), position(rng), position(rng)}, radius(rng),
            objects.size() % 2 ? odd : even});
    }
    for (int i = 0; i < triangles; ++i) {
        const Point3 a{position(rng), position(rng), position(rng)};
        const bool flat = i % 5 == 0;
        const Point3 b = a + Vec3{offset(rng), offset(rng), flat ? 0.0 : offset(rng)};
        const Point3 c = a + Vec3{offset(rng), offset(rng), flat ? 0.0 : offset(rng)};
        objects.add(make_triangle(a, b, c, objects.size() % 2 ? odd : even));
    }
    if (grid_size > 0) {
        const Mesh grid = grid_mesh(grid_size, 0.5);
        for (const Mesh::Face& face : grid.faces) {
            objects.add(make_triangle(
                grid.vertices[face[0]], grid.vertices[face[1]], grid.vertices[face[2]], even));
        }
    }
    return objects;
}

Objects spheres_at(const std::vector<Point3>& centers) {
    Objects objects;
    for (const Point3& center : centers) {
        objects.spheres.push_back(Sphere{center, 0.5, material});
    }
    return objects;
}

bool same_box(const Aabb& lhs, const Aabb& rhs) {
    return lhs.min == rhs.min && lhs.max == rhs.max;
}

// The box a BvhNode stores for `box`: rounded outward to floats.
Aabb stored(const Aabb& box) {
    BvhNode node;
    node.set_bounds(box);
    return node.bounds();
}

// Checks the structural invariants of a built tree.
void validate(const Bvh& bvh, const Objects& objects) {
    const std::size_t total = objects.size();
    const auto nodes = bvh.nodes();
    const auto refs = bvh.primitives();

    // Each primitive appears exactly once.
    assert(refs.size() == total);
    std::set<std::pair<PrimitiveKind, std::uint32_t>> unique_refs;
    for (const PrimitiveRef& ref : refs) {
        assert(ref.kind == PrimitiveKind::sphere || ref.kind == PrimitiveKind::triangle);
        assert(ref.index < (ref.kind == PrimitiveKind::sphere ? objects.spheres.size()
                                                              : objects.triangles.size()));
        unique_refs.insert({ref.kind, ref.index});
    }
    assert(unique_refs.size() == total);

    if (total == 0) {
        assert(nodes.empty());
        assert(bvh.leaf_count() == 0 && bvh.max_depth() == 0);
        return;
    }

    // Full binary tree.
    assert(nodes.size() == 2 * bvh.leaf_count() - 1);
    assert(nodes.size() <= 2 * total - 1);

    std::vector<int> node_seen(nodes.size(), 0);
    std::vector<int> ref_seen(refs.size(), 0);
    int deepest = 0;

    const std::function<void(std::size_t, int)> walk = [&](std::size_t i, int depth) {
        const BvhNode& node = nodes[i];
        ++node_seen[i];
        deepest = std::max(deepest, depth);

        if (!node.is_leaf()) {
            // Children follow their parent, so no cycles.
            const std::size_t left = node.first_or_left;
            assert(left > i && left + 1 < nodes.size());
            assert(node.bounds().contains(nodes[left].bounds()));
            assert(node.bounds().contains(nodes[left + 1].bounds()));
            // Interior bounds are the union of the children. Exact even after
            // rounding: rounding outward preserves order, so it commutes with
            // min and max.
            Aabb children = nodes[left].bounds();
            children.expand(nodes[left + 1].bounds());
            assert(same_box(node.bounds(), children));
            walk(left, depth + 1);
            walk(left + 1, depth + 1);
            return;
        }

        assert(static_cast<std::size_t>(node.first_or_left) + node.count <= refs.size());
        Aabb leaf_union;
        std::set<std::tuple<double, double, double>> centroids;
        for (std::uint32_t r = node.first_or_left; r < node.first_or_left + node.count; ++r) {
            ++ref_seen[r];
            const Aabb bounds = primitive_bounds(objects.view(), refs[r]);
            assert(node.bounds().contains(bounds));
            leaf_union.expand(bounds);
            const Point3 c = bounds.centroid();
            centroids.insert({c.x(), c.y(), c.z()});
        }
        // Leaf bounds are the union of their primitives, rounded outward.
        assert(same_box(node.bounds(), stored(leaf_union)));
        // Oversized leaves only for coincident centroids.
        assert(node.count <= bvh.max_leaf_size() || centroids.size() == 1);
    };
    walk(0, 1);

    for (const int seen : node_seen) assert(seen == 1);   // all reachable, once
    for (const int seen : ref_seen) assert(seen == 1);    // leaf ranges tile the array
    assert(deepest == bvh.max_depth());
}

constexpr double t_min = 0.001;
constexpr double infinity = std::numeric_limits<double>::infinity();

bool same_hit(const HitRecord& lhs, const HitRecord& rhs) {
    if (lhs.hit != rhs.hit) return false;
    if (!lhs.hit) return true;
    return lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
        && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id;
}

// Rays from inside and outside the scene, axis-parallel and unnormalized.
Ray random_ray(std::mt19937& rng, const Scene& scene) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> coordinate(-15.0, 15.0);
    std::uniform_real_distribution<double> component(-1.0, 1.0);

    const Point3 origin{coordinate(rng), coordinate(rng), coordinate(rng)};
    Vec3 direction;
    if (unit(rng) < 0.5) {
        const GeometryView geometry = scene.geometry();
        const std::size_t target = rng() % geometry.primitive_count();
        const PrimitiveRef ref = target < geometry.spheres.size()
            ? PrimitiveRef{PrimitiveKind::sphere, static_cast<std::uint32_t>(target)}
            : PrimitiveRef{PrimitiveKind::triangle,
                           static_cast<std::uint32_t>(target - geometry.spheres.size())};
        direction = primitive_bounds(geometry, ref).centroid() - origin;
    } else {
        direction = Vec3{component(rng), component(rng), component(rng)};
    }

    const double zero_roll = unit(rng);
    const std::size_t axis = rng() % 3;
    if (zero_roll < 0.20) {
        direction[axis] = 0.0;
    }
    if (zero_roll < 0.05) {
        direction[(axis + 1) % 3] = (rng() % 2) ? 0.0 : -0.0;
    }
    if (direction.length_squared() < 1e-6) {
        direction = Vec3{0.0, 0.0, -1.0};
    }
    std::uniform_real_distribution<double> length(0.1, 10.0);
    return Ray{origin, direction * length(rng)};
}

double random_t_max(std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> finite(0.5, 30.0);
    return unit(rng) < 0.7 ? infinity : finite(rng);
}

int ceil_log2(std::size_t n) {
    int result = 0;
    while ((std::size_t{1} << result) < n) ++result;
    return result;
}

// Rounding must land on the correct side and be as tight as possible: the
// next float inward is already on the wrong side.
void check_rounding(double value) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    const float down = round_down_to_float(value);
    const float up = round_up_to_float(value);
    assert(down <= value && up >= value);
    assert(std::nextafter(down, inf) > value);
    assert(std::nextafter(up, -inf) < value);
    if (static_cast<double>(static_cast<float>(value)) == value) {
        assert(down == value && up == value);   // exact floats stay put
    } else {
        assert(std::nextafter(down, inf) == up);  // one float step apart
    }
}

void test_round_to_float() {
    for (const double value : {0.0, 1.0, -1.0, 0.5, 0.1, -0.1, 1.0 / 3.0, -2.0 / 3.0,
                               1e-30, -1e-30, 123456.789, -98765.4321, 3.0e38}) {
        check_rounding(value);
    }
    std::mt19937 rng{11};
    std::uniform_real_distribution<double> uniform{-1000.0, 1000.0};
    for (int i = 0; i < 10000; ++i) {
        check_rounding(uniform(rng));
    }

    // Beyond the float range and infinities.
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr float float_max = std::numeric_limits<float>::max();
    assert(round_down_to_float(1e300) == float_max && round_up_to_float(1e300) == inf);
    assert(round_down_to_float(-1e300) == -inf && round_up_to_float(-1e300) == -float_max);
    assert(round_down_to_float(inf) == inf && round_up_to_float(-inf) == -inf);
}

void test_node_bounds() {
    Aabb box;
    box.expand(Point3{0.1, -0.2, 1.0 / 3.0});
    box.expand(Point3{0.7, 0.3, 2.0});
    BvhNode node;
    node.set_bounds(box);
    const Aabb rounded = node.bounds();
    assert(rounded.contains(box));
    for (std::size_t axis = 0; axis < 3; ++axis) {
        assert(rounded.min[axis] == round_down_to_float(box.min[axis]));
        assert(rounded.max[axis] == round_up_to_float(box.max[axis]));
    }
    // Exactly representable bounds (2.0) are kept as they are.
    assert(rounded.max[2] == 2.0);
}

void test_empty() {
    const Objects objects;
    Bvh bvh;
    bvh.build(objects.view());
    assert(bvh.nodes().empty() && bvh.primitives().empty());
    validate(bvh, objects);
}

void test_single_sphere() {
    const Objects objects = spheres_at({Point3{1.0, 2.0, 3.0}});
    Bvh bvh;
    bvh.build(objects.view());
    assert(bvh.nodes().size() == 1);
    assert(bvh.nodes()[0].is_leaf() && bvh.nodes()[0].count == 1);
    assert(same_box(bvh.nodes()[0].bounds(), stored(sphere_bounds(objects.spheres[0]))));
    assert(bvh.max_depth() == 1);
    validate(bvh, objects);
}

void test_leaf_threshold() {
    // Heavily overlapping spheres: splitting would not shrink the boxes, so
    // SAH keeps them in one leaf.
    const Objects overlapping =
        spheres_at({{0, 0, 0}, {0.01, 0, 0}, {0.02, 0, 0}, {0.03, 0, 0}});
    Bvh bvh;
    bvh.build(overlapping.view(), 4);
    assert(bvh.nodes().size() == 1);
    validate(bvh, overlapping);

    // Same count, far apart: SAH splits even though 4 <= max_leaf_size.
    const Objects spread = spheres_at({{0, 0, 0}, {10, 0, 0}, {20, 0, 0}, {30, 0, 0}});
    bvh.build(spread.view(), 4);
    assert(bvh.nodes().size() > 1);
    validate(bvh, spread);

    // Above max_leaf_size a node is always split, even when SAH prefers a leaf.
    const Objects five = spheres_at(
        {{0, 0, 0}, {0.01, 0, 0}, {0.02, 0, 0}, {0.03, 0, 0}, {0.04, 0, 0}});
    bvh.build(five.view(), 4);
    assert(bvh.nodes().size() >= 3);
    validate(bvh, five);
}

void test_identical_centroids() {
    // Coincident centroids: one leaf.
    const Objects same(spheres_at(std::vector<Point3>(100, Point3{1.0, 1.0, 1.0})));
    Bvh bvh;
    bvh.build(same.view(), 4);
    assert(bvh.nodes().size() == 1 && bvh.nodes()[0].count == 100);
    validate(bvh, same);

    std::vector<Point3> centers(50, Point3{0.0, 0.0, 0.0});
    for (int i = 0; i < 50; ++i) centers.emplace_back(i + 1.0, 0.5 * i, -i);
    const Objects mixed = spheres_at(centers);
    bvh.build(mixed.view(), 4);
    validate(bvh, mixed);
}

void test_random_scenes() {
    std::mt19937 rng{1234};
    const Objects objects = random_scene(rng, 300, 300, 20);   // 600 + 800 faces
    assert(objects.size() == 1400);
    for (const std::uint32_t leaf_size : {1u, 2u, 4u, 8u}) {
        Bvh bvh;
        bvh.build(objects.view(), leaf_size);
        validate(bvh, objects);
    }
}

void test_sah_isolates_outlier() {
    // Nine clustered spheres and one far away. A median split would put the
    // outlier with four cluster spheres in one large box; SAH separates it.
    std::vector<Point3> centers;
    for (int i = 0; i < 9; ++i) centers.emplace_back(0.1 * i, 0.0, 0.0);
    centers.emplace_back(100.0, 0.0, 0.0);
    const Objects objects = spheres_at(centers);
    Bvh bvh;
    bvh.build(objects.view(), 1);
    validate(bvh, objects);

    const BvhNode& root = bvh.nodes()[0];
    assert(!root.is_leaf());
    const BvhNode& right = bvh.nodes()[root.first_or_left + 1];
    assert(right.is_leaf() && right.count == 1);
    assert(same_box(right.bounds(), stored(sphere_bounds(objects.spheres[9]))));
}

void test_depth_limit() {
    // Exponentially spaced spheres: every SAH split peels off only the last
    // few, so an unguarded tree would be about as deep as the sphere count.
    for (const int n : {100, 300}) {
        std::vector<Point3> centers;
        for (int i = 0; i < n; ++i) centers.emplace_back(std::ldexp(1.0, i), 0.0, 0.0);
        const Objects objects = spheres_at(centers);
        Bvh bvh;
        bvh.build(objects.view(), 1);   // must not throw
        validate(bvh, objects);
        std::cout << n << " exponentially spaced spheres: depth " << bvh.max_depth() << "\n";
        assert(bvh.max_depth() <= bvh_max_depth);
        assert(bvh.max_depth() > ceil_log2(static_cast<std::size_t>(n)) + 1);
    }
}

void test_deterministic_and_rebuild() {
    std::mt19937 rng{7};
    const Objects objects = random_scene(rng, 100, 100, 8);
    Bvh first;
    Bvh second;
    first.build(objects.view());
    second.build(objects.view());
    assert(first.nodes().size() == second.nodes().size());
    for (std::size_t i = 0; i < first.nodes().size(); ++i) {
        const BvhNode& a = first.nodes()[i];
        const BvhNode& b = second.nodes()[i];
        assert(same_box(a.bounds(), b.bounds()));
        assert(a.first_or_left == b.first_or_left && a.count == b.count);
    }
    for (std::size_t i = 0; i < first.primitives().size(); ++i) {
        assert(first.primitives()[i].kind == second.primitives()[i].kind);
        assert(first.primitives()[i].index == second.primitives()[i].index);
    }

    const Objects smaller = random_scene(rng, 10, 5, 0);
    first.build(smaller.view(), 2);
    assert(first.max_leaf_size() == 2);
    validate(first, smaller);
    first.build(Objects{}.view());
    validate(first, Objects{});
}

void test_parallel_build_matches_serial() {
    std::mt19937 rng{11};
    // Over parallel_min_primitives (4096), so the top levels really run in
    // parallel. The grid adds many equal-sized, regularly spaced triangles.
    const Objects objects = random_scene(rng, 3000, 3000, 40);
    assert(objects.view().primitive_count() > 8192);

    for (const std::uint32_t leaf_size : {1u, 4u}) {
        Bvh serial;
        serial.build(objects.view(), leaf_size, 1);
        for (const int threads : {2, 3, 4, 8, 16}) {
            // Repeated: a race would show up only for some thread timings.
            for (int repeat = 0; repeat < 3; ++repeat) {
                Bvh parallel;
                parallel.build(objects.view(), leaf_size, threads);
                // Bitwise, not just numerically: the parallel build must visit
                // primitives in the same order as the serial one. (min/max is
                // order-dependent for -0.0 vs +0.0, so a different order can
                // change the bits of a bound without changing its value.)
                assert(parallel.nodes().size() == serial.nodes().size());
                assert(std::memcmp(parallel.nodes().data(), serial.nodes().data(),
                                   serial.nodes().size_bytes()) == 0);
                assert(parallel.primitives().size() == serial.primitives().size());
                for (std::size_t i = 0; i < serial.primitives().size(); ++i) {
                    assert(parallel.primitives()[i].kind == serial.primitives()[i].kind);
                    assert(parallel.primitives()[i].index == serial.primitives()[i].index);
                }
                assert(parallel.leaf_count() == serial.leaf_count());
                assert(parallel.max_depth() == serial.max_depth());
            }
        }
        validate(serial, objects);
    }

    Bvh bvh;
    bool threw = false;
    try {
        bvh.build(objects.view(), 4, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_traversal_matches_brute_force() {
    std::mt19937 rng{2024};
    Scene scene;
    const MaterialId red = scene.add_material(Lambertian{Color{0.8, 0.1, 0.1}});
    const MaterialId blue = scene.add_material(Lambertian{Color{0.1, 0.1, 0.8}});

    const Objects objects = random_scene(rng, 200, 200, 0, red, blue);
    for (const Sphere& sphere : objects.spheres) {
        scene.add_sphere(sphere.center, sphere.radius, sphere.material_id);
    }
    for (const Triangle& triangle : objects.triangles) {
        scene.add_triangle(triangle.a, triangle.b, triangle.c, triangle.material_id);
    }
    scene.add_mesh(grid_mesh(15, 0.5), blue);
    // Large sphere whose box overlaps everything.
    scene.add_sphere(Point3{0.0, -1010.0, 0.0}, 1000.0, red);
    const std::size_t primitive_count = scene.primitive_count();

    constexpr int rays = 10'000;
    for (const std::uint32_t leaf_size : {1u, 4u, 16u}) {
        Bvh bvh;
        bvh.build(scene.geometry(), leaf_size);

        TraversalCounters counters;
        int hits = 0;
        for (int i = 0; i < rays; ++i) {
            const Ray ray = random_ray(rng, scene);
            const double t_max = random_t_max(rng);
            const HitRecord expected = scene.intersect_brute_force(ray, t_min, t_max);
            const HitRecord actual =
                bvh.intersect(scene.geometry(), ray, t_min, t_max, counters);
            assert(same_hit(actual, expected));
            hits += expected.hit ? 1 : 0;
        }
        assert(hits > rays / 4);

        const double boxes_per_ray = static_cast<double>(counters.aabb_tests) / rays;
        const double primitives_per_ray =
            static_cast<double>(counters.primitive_tests) / rays;
        std::cout << "leaf size " << leaf_size << ": " << hits << "/" << rays
                  << " hits, " << boxes_per_ray << " box tests and "
                  << primitives_per_ray << " primitive tests per ray (brute force: "
                  << primitive_count << ")\n";
        assert(primitives_per_ray < 0.1 * static_cast<double>(primitive_count));
    }
}

void test_traversal_cases() {
    Bvh bvh;
    TraversalCounters counters;
    const Ray down_z{Point3{0.0, 0.0, 10.0}, Vec3{0.0, 0.0, -1.0}};

    // Empty BVH.
    const Objects empty;
    bvh.build(empty.view());
    assert(!bvh.intersect(empty.view(), down_z, t_min, infinity, counters).hit);
    assert(counters.aabb_tests == 0 && counters.primitive_tests == 0);

    // Near hit must win over the first hit found.
    const Objects spheres = spheres_at({{0, 0, -5}, {3, 3, 3}, {-3, -3, 0}, {0, 0, 5}});
    bvh.build(spheres.view(), 1);
    const HitRecord near = bvh.intersect(spheres.view(), down_z, t_min, infinity, counters);
    assert(near.hit && near.t == 4.5);
    const Ray up_z{Point3{0.0, 0.0, -10.0}, Vec3{0.0, 0.0, 1.0}};
    const HitRecord near_from_below = bvh.intersect(spheres.view(), up_z, t_min, infinity, counters);
    assert(near_from_below.hit && near_from_below.t == 4.5);

    assert(!bvh.intersect(spheres.view(), down_z, t_min, 4.5, counters).hit);
    assert(bvh.intersect(spheres.view(), down_z, t_min, 4.6, counters).t == 4.5);
    assert(bvh.intersect(spheres.view(), down_z, t_min, 10.0, counters).t == 4.5);

    // Inside the root box, between primitives.
    const Ray between{Point3{1.5, -1.5, 1.0}, Vec3{1.0, -1.0, 0.0}};
    assert(!bvh.intersect(spheres.view(), between, t_min, infinity, counters).hit);

    // Miss at the root.
    TraversalCounters far_counters;
    const Ray far_away{Point3{100.0, 100.0, 100.0}, Vec3{1.0, 0.0, 0.0}};
    assert(!bvh.intersect(spheres.view(), far_away, t_min, infinity, far_counters).hit);
    assert(far_counters.aabb_tests == 1 && far_counters.primitive_tests == 0);

    // Origin inside a sphere.
    const Ray inside{Point3{0.0, 0.0, 5.0}, Vec3{0.0, 0.0, -1.0}};
    const HitRecord exit = bvh.intersect(spheres.view(), inside, t_min, infinity, counters);
    assert(exit.hit && exit.t == 0.5 && !exit.front_face);
}

// The nearer child is visited first, from either direction.
void test_ordered_traversal() {
    const Objects spheres = spheres_at({{0, 0, -5}, {0, 0, 5}});
    Bvh bvh;
    bvh.build(spheres.view(), 1);
    assert(bvh.nodes().size() == 3);

    const Ray down_z{Point3{0.0, 0.0, 10.0}, Vec3{0.0, 0.0, -1.0}};
    const Ray up_z{Point3{0.0, 0.0, -10.0}, Vec3{0.0, 0.0, 1.0}};
    for (const Ray& ray : {down_z, up_z}) {
        TraversalCounters counters;
        const HitRecord hit = bvh.intersect(spheres.view(), ray, t_min, infinity, counters);
        assert(hit.hit && hit.t == 4.5);
        assert(counters.aabb_tests == 3);
        assert(counters.primitive_tests == 1);
    }

    // Only the hit child is pushed.
    TraversalCounters counters;
    const Ray across{Point3{10.0, 0.0, 5.0}, Vec3{-1.0, 0.0, 0.0}};
    const HitRecord hit = bvh.intersect(spheres.view(), across, t_min, infinity, counters);
    assert(hit.hit && hit.t == 9.5);
    assert(counters.aabb_tests == 3 && counters.primitive_tests == 1);
}

void test_invalid_leaf_size() {
    bool threw = false;
    try {
        Bvh bvh;
        bvh.build(Objects{}.view(), 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    test_round_to_float();
    test_node_bounds();
    test_empty();
    test_single_sphere();
    test_leaf_threshold();
    test_identical_centroids();
    test_random_scenes();
    test_sah_isolates_outlier();
    test_depth_limit();
    test_deterministic_and_rebuild();
    test_parallel_build_matches_serial();
    test_invalid_leaf_size();
    test_traversal_cases();
    test_ordered_traversal();
    test_traversal_matches_brute_force();
}
