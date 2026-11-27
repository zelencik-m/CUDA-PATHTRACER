#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "accel/Bvh.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleMesh.h"
#include "scene/Scene.h"

namespace {

using namespace pathtracer;
using Objects = std::vector<std::unique_ptr<Hittable>>;

constexpr MaterialId material = 0;

std::size_t total_primitives(std::span<const std::unique_ptr<Hittable>> objects) {
    std::size_t total = 0;
    for (const auto& object : objects) {
        total += object->primitive_count();
    }
    return total;
}

// Flat grid in the y = 0 plane with 2 * size * size faces.
TriangleMesh grid_mesh(int size, double spacing) {
    std::vector<Point3> vertices;
    for (int z = 0; z <= size; ++z) {
        for (int x = 0; x <= size; ++x) {
            vertices.emplace_back(x * spacing, 0.0, z * spacing);
        }
    }
    std::vector<TriangleMesh::Face> faces;
    const auto vertex = [size](int x, int z) {
        return static_cast<std::size_t>(z * (size + 1) + x);
    };
    for (int z = 0; z < size; ++z) {
        for (int x = 0; x < size; ++x) {
            faces.push_back({vertex(x, z), vertex(x + 1, z), vertex(x + 1, z + 1)});
            faces.push_back({vertex(x, z), vertex(x + 1, z + 1), vertex(x, z + 1)});
        }
    }
    return TriangleMesh{std::move(vertices), std::move(faces), material};
}

// Random spheres and triangles (every 5th triangle axis-aligned, so its box is
// flat), plus one grid mesh. Objects alternate between two material ids.
Objects random_scene(std::mt19937& rng, int spheres, int triangles, int grid_size,
                     MaterialId even = material, MaterialId odd = material) {
    std::uniform_real_distribution<double> position(-10.0, 10.0);
    std::uniform_real_distribution<double> radius(0.05, 2.0);
    std::uniform_real_distribution<double> offset(-1.0, 1.0);

    Objects objects;
    for (int i = 0; i < spheres; ++i) {
        objects.push_back(std::make_unique<Sphere>(
            Point3{position(rng), position(rng), position(rng)}, radius(rng),
            objects.size() % 2 ? odd : even));
    }
    for (int i = 0; i < triangles; ++i) {
        const Point3 a{position(rng), position(rng), position(rng)};
        const bool flat = i % 5 == 0;
        const Point3 b = a + Vec3{offset(rng), offset(rng), flat ? 0.0 : offset(rng)};
        const Point3 c = a + Vec3{offset(rng), offset(rng), flat ? 0.0 : offset(rng)};
        objects.push_back(std::make_unique<Triangle>(a, b, c, objects.size() % 2 ? odd : even));
    }
    if (grid_size > 0) {
        objects.push_back(std::make_unique<TriangleMesh>(grid_mesh(grid_size, 0.5)));
    }
    return objects;
}

Objects spheres_at(const std::vector<Point3>& centers) {
    Objects objects;
    for (const Point3& center : centers) {
        objects.push_back(std::make_unique<Sphere>(center, 0.5, material));
    }
    return objects;
}

bool same_box(const Aabb& lhs, const Aabb& rhs) {
    return lhs.min == rhs.min && lhs.max == rhs.max;
}

// Walks the whole tree and checks every structural invariant.
void validate(const Bvh& bvh, const Objects& objects) {
    const std::size_t total = total_primitives(objects);
    const auto nodes = bvh.nodes();
    const auto refs = bvh.primitives();

    // Every (object, index) pair appears exactly once: nothing lost or duplicated.
    assert(refs.size() == total);
    std::set<std::pair<std::uint32_t, std::uint32_t>> unique_refs;
    for (const PrimitiveRef& ref : refs) {
        assert(ref.object < objects.size());
        assert(ref.index < objects[ref.object]->primitive_count());
        unique_refs.insert({ref.object, ref.index});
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
            // Children come after their parent, so there can be no cycles.
            const std::size_t left = node.first_or_left;
            assert(left > i && left + 1 < nodes.size());
            assert(node.bounds.contains(nodes[left].bounds));
            assert(node.bounds.contains(nodes[left + 1].bounds));
            // Interior bounds are exactly the union of the children.
            Aabb children = nodes[left].bounds;
            children.expand(nodes[left + 1].bounds);
            assert(same_box(node.bounds, children));
            walk(left, depth + 1);
            walk(left + 1, depth + 1);
            return;
        }

        assert(static_cast<std::size_t>(node.first_or_left) + node.count <= refs.size());
        Aabb leaf_union;
        std::set<std::tuple<double, double, double>> centroids;
        for (std::uint32_t r = node.first_or_left; r < node.first_or_left + node.count; ++r) {
            ++ref_seen[r];
            const Aabb bounds = objects[refs[r].object]->primitive_bounds(refs[r].index);
            assert(node.bounds.contains(bounds));
            leaf_union.expand(bounds);
            const Point3 c = bounds.centroid();
            centroids.insert({c.x(), c.y(), c.z()});
        }
        // Leaf bounds are tight: exactly the union of their primitives.
        assert(same_box(node.bounds, leaf_union));
        // Oversized leaves only when nothing could separate the centroids.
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

// Rays that stress the corner cases: origins inside and outside the scene,
// zero direction components (inv_dir = +-inf), unnormalized lengths, and a
// share aimed at a random primitive so that many rays actually hit.
Ray random_ray(std::mt19937& rng, const Scene& scene) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> coordinate(-15.0, 15.0);
    std::uniform_real_distribution<double> component(-1.0, 1.0);

    const Point3 origin{coordinate(rng), coordinate(rng), coordinate(rng)};
    Vec3 direction;
    if (unit(rng) < 0.5) {
        const auto& objects = scene.hittables();
        const Hittable& target = *objects[rng() % objects.size()];
        const Aabb bounds = target.primitive_bounds(rng() % target.primitive_count());
        direction = bounds.centroid() - origin;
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

void test_empty() {
    const Objects objects;
    Bvh bvh;
    bvh.build(objects);
    assert(bvh.nodes().empty() && bvh.primitives().empty());
    validate(bvh, objects);
}

void test_single_sphere() {
    const Objects objects = spheres_at({Point3{1.0, 2.0, 3.0}});
    Bvh bvh;
    bvh.build(objects);
    assert(bvh.nodes().size() == 1);
    assert(bvh.nodes()[0].is_leaf() && bvh.nodes()[0].count == 1);
    assert(same_box(bvh.nodes()[0].bounds, objects[0]->primitive_bounds(0)));
    assert(bvh.max_depth() == 1);
    validate(bvh, objects);
}

void test_leaf_threshold() {
    // Exactly max_leaf_size primitives fit in one leaf; one more splits.
    const Objects four = spheres_at({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}});
    Bvh bvh;
    bvh.build(four, 4);
    assert(bvh.nodes().size() == 1);
    validate(bvh, four);

    const Objects five = spheres_at({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}, {4, 0, 0}});
    bvh.build(five, 4);
    assert(bvh.nodes().size() == 3);
    validate(bvh, five);
}

void test_identical_centroids() {
    // No axis separates the centroids: the build must stop with one big leaf.
    const Objects same(spheres_at(std::vector<Point3>(100, Point3{1.0, 1.0, 1.0})));
    Bvh bvh;
    bvh.build(same, 4);
    assert(bvh.nodes().size() == 1 && bvh.nodes()[0].count == 100);
    validate(bvh, same);

    // Half identical, half spread out: still terminates, still valid.
    std::vector<Point3> centers(50, Point3{0.0, 0.0, 0.0});
    for (int i = 0; i < 50; ++i) centers.emplace_back(i + 1.0, 0.5 * i, -i);
    const Objects mixed = spheres_at(centers);
    bvh.build(mixed, 4);
    validate(bvh, mixed);
}

void test_random_scenes() {
    std::mt19937 rng{1234};
    const Objects objects = random_scene(rng, 300, 300, 20);   // 600 + 800 faces
    assert(total_primitives(objects) == 1400);
    for (const std::uint32_t leaf_size : {1u, 2u, 4u, 8u}) {
        Bvh bvh;
        bvh.build(objects, leaf_size);
        validate(bvh, objects);
    }
}

void test_balanced_depth() {
    // Median split halves the count at every level, so with one primitive per
    // leaf the depth is exactly ceil(log2 N) + 1.
    std::mt19937 rng{99};
    for (const int n : {1, 2, 3, 7, 8, 9, 100, 1000}) {
        const Objects objects = random_scene(rng, n, 0, 0);
        Bvh bvh;
        bvh.build(objects, 1);
        validate(bvh, objects);
        assert(bvh.max_depth() == ceil_log2(static_cast<std::size_t>(n)) + 1);
        assert(bvh.leaf_count() == static_cast<std::size_t>(n));
    }
}

void test_deterministic_and_rebuild() {
    std::mt19937 rng{7};
    const Objects objects = random_scene(rng, 100, 100, 8);
    Bvh first;
    Bvh second;
    first.build(objects);
    second.build(objects);
    assert(first.nodes().size() == second.nodes().size());
    for (std::size_t i = 0; i < first.nodes().size(); ++i) {
        const BvhNode& a = first.nodes()[i];
        const BvhNode& b = second.nodes()[i];
        assert(same_box(a.bounds, b.bounds));
        assert(a.first_or_left == b.first_or_left && a.count == b.count);
    }
    for (std::size_t i = 0; i < first.primitives().size(); ++i) {
        assert(first.primitives()[i].object == second.primitives()[i].object);
        assert(first.primitives()[i].index == second.primitives()[i].index);
    }

    // Rebuilding the same Bvh object over another scene leaves no stale state.
    const Objects smaller = random_scene(rng, 10, 5, 0);
    first.build(smaller, 2);
    assert(first.max_leaf_size() == 2);
    validate(first, smaller);
    first.build(Objects{});
    validate(first, Objects{});
}

void test_traversal_matches_brute_force() {
    std::mt19937 rng{2024};
    Scene scene;
    const MaterialId red = scene.add_material(Lambertian{Color{0.8, 0.1, 0.1}});
    const MaterialId blue = scene.add_material(Lambertian{Color{0.1, 0.1, 0.8}});

    // Spheres from small to large, triangles with some flat boxes, a grid
    // mesh, and two materials so that a wrong winner is visible.
    for (auto& object : random_scene(rng, 200, 200, 15, red, blue)) {
        scene.add_hittable(std::move(object));
    }
    // One giant sphere whose box overlaps everything, like the ground spheres.
    scene.add_hittable(Sphere{Point3{0.0, -1010.0, 0.0}, 1000.0, red});
    const std::size_t primitive_count = total_primitives(scene.hittables());

    constexpr int rays = 10'000;
    for (const std::uint32_t leaf_size : {1u, 4u, 16u}) {
        Bvh bvh;
        bvh.build(scene.hittables(), leaf_size);

        TraversalCounters counters;
        int hits = 0;
        for (int i = 0; i < rays; ++i) {
            const Ray ray = random_ray(rng, scene);
            const double t_max = random_t_max(rng);
            const HitRecord expected = scene.intersect_brute_force(ray, t_min, t_max);
            const HitRecord actual =
                bvh.intersect(scene.hittables(), ray, t_min, t_max, counters);
            assert(same_hit(actual, expected));
            hits += expected.hit ? 1 : 0;
        }
        // The test is only meaningful if a good share of rays hit something.
        assert(hits > rays / 4);

        const double boxes_per_ray = static_cast<double>(counters.aabb_tests) / rays;
        const double primitives_per_ray =
            static_cast<double>(counters.primitive_tests) / rays;
        std::cout << "leaf size " << leaf_size << ": " << hits << "/" << rays
                  << " hits, " << boxes_per_ray << " box tests and "
                  << primitives_per_ray << " primitive tests per ray (brute force: "
                  << primitive_count << ")\n";
        // Far less work than testing every primitive.
        assert(primitives_per_ray < 0.1 * static_cast<double>(primitive_count));
    }
}

void test_traversal_cases() {
    Bvh bvh;
    TraversalCounters counters;
    const Ray down_z{Point3{0.0, 0.0, 10.0}, Vec3{0.0, 0.0, -1.0}};

    // Empty BVH: no hit, no work.
    const Objects empty;
    bvh.build(empty);
    assert(!bvh.intersect(empty, down_z, t_min, infinity, counters).hit);
    assert(counters.aabb_tests == 0 && counters.primitive_tests == 0);

    // Far sphere first in the list, near sphere last, one per leaf: traversal
    // must not stop at whichever hit it finds first.
    const Objects spheres = spheres_at({{0, 0, -5}, {3, 3, 3}, {-3, -3, 0}, {0, 0, 5}});
    bvh.build(spheres, 1);
    const HitRecord near = bvh.intersect(spheres, down_z, t_min, infinity, counters);
    assert(near.hit && near.t == 4.5);
    // Same from the other side, so whichever fixed child order a traversal
    // uses, one of the two rays reaches the far sphere's subtree first.
    const Ray up_z{Point3{0.0, 0.0, -10.0}, Vec3{0.0, 0.0, 1.0}};
    const HitRecord near_from_below = bvh.intersect(spheres, up_z, t_min, infinity, counters);
    assert(near_from_below.hit && near_from_below.t == 4.5);

    // t_max just before the first hit: nothing; just after: the hit.
    assert(!bvh.intersect(spheres, down_z, t_min, 4.5, counters).hit);
    assert(bvh.intersect(spheres, down_z, t_min, 4.6, counters).t == 4.5);
    // t_max between the two spheres on the ray still finds the near one.
    assert(bvh.intersect(spheres, down_z, t_min, 10.0, counters).t == 4.5);

    // Inside the root box but between primitives: no hit.
    const Ray between{Point3{1.5, -1.5, 1.0}, Vec3{1.0, -1.0, 0.0}};
    assert(!bvh.intersect(spheres, between, t_min, infinity, counters).hit);

    // A ray far away from everything tests the root box only.
    TraversalCounters far_counters;
    const Ray far_away{Point3{100.0, 100.0, 100.0}, Vec3{1.0, 0.0, 0.0}};
    assert(!bvh.intersect(spheres, far_away, t_min, infinity, far_counters).hit);
    assert(far_counters.aabb_tests == 1 && far_counters.primitive_tests == 0);

    // A ray starting inside a sphere reports the far root.
    const Ray inside{Point3{0.0, 0.0, 5.0}, Vec3{0.0, 0.0, -1.0}};
    const HitRecord exit = bvh.intersect(spheres, inside, t_min, infinity, counters);
    assert(exit.hit && exit.t == 0.5 && !exit.front_face);
}

// Ordered traversal: the nearer child is visited first, so the far leaf is
// dropped by its entry distance and never tests its primitive. Checked from
// both directions because a fixed child order passes one of them by luck.
void test_ordered_traversal() {
    const Objects spheres = spheres_at({{0, 0, -5}, {0, 0, 5}});
    Bvh bvh;
    bvh.build(spheres, 1);
    assert(bvh.nodes().size() == 3);

    const Ray down_z{Point3{0.0, 0.0, 10.0}, Vec3{0.0, 0.0, -1.0}};
    const Ray up_z{Point3{0.0, 0.0, -10.0}, Vec3{0.0, 0.0, 1.0}};
    for (const Ray& ray : {down_z, up_z}) {
        TraversalCounters counters;
        const HitRecord hit = bvh.intersect(spheres, ray, t_min, infinity, counters);
        assert(hit.hit && hit.t == 4.5);
        // Root box, then both children; only the near leaf is opened.
        assert(counters.aabb_tests == 3);
        assert(counters.primitive_tests == 1);
    }

    // A ray through one child's box only: the missed child is never pushed.
    TraversalCounters counters;
    const Ray across{Point3{10.0, 0.0, 5.0}, Vec3{-1.0, 0.0, 0.0}};
    const HitRecord hit = bvh.intersect(spheres, across, t_min, infinity, counters);
    assert(hit.hit && hit.t == 9.5);
    assert(counters.aabb_tests == 3 && counters.primitive_tests == 1);
}

void test_invalid_leaf_size() {
    bool threw = false;
    try {
        Bvh bvh;
        bvh.build(Objects{}, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    test_empty();
    test_single_sphere();
    test_leaf_threshold();
    test_identical_centroids();
    test_random_scenes();
    test_balanced_depth();
    test_deterministic_and_rebuild();
    test_invalid_leaf_size();
    test_traversal_cases();
    test_ordered_traversal();
    test_traversal_matches_brute_force();
}
