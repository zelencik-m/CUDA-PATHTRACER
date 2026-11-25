#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "accel/Bvh.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleMesh.h"

namespace {

using namespace pathtracer;
using Objects = std::vector<std::unique_ptr<Hittable>>;

constexpr MaterialId material = 0;

std::size_t total_primitives(const Objects& objects) {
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
// flat), plus one grid mesh.
Objects random_scene(std::mt19937& rng, int spheres, int triangles, int grid_size) {
    std::uniform_real_distribution<double> position(-10.0, 10.0);
    std::uniform_real_distribution<double> radius(0.05, 2.0);
    std::uniform_real_distribution<double> offset(-1.0, 1.0);

    Objects objects;
    for (int i = 0; i < spheres; ++i) {
        objects.push_back(std::make_unique<Sphere>(
            Point3{position(rng), position(rng), position(rng)}, radius(rng), material));
    }
    for (int i = 0; i < triangles; ++i) {
        const Point3 a{position(rng), position(rng), position(rng)};
        const bool flat = i % 5 == 0;
        const Point3 b = a + Vec3{offset(rng), offset(rng), flat ? 0.0 : offset(rng)};
        const Point3 c = a + Vec3{offset(rng), offset(rng), flat ? 0.0 : offset(rng)};
        objects.push_back(std::make_unique<Triangle>(a, b, c, material));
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
}
