#include "accel/Bvh.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>

namespace pathtracer {

// Build-time data for one primitive. Bounds and centroid are computed once
// (one virtual call per primitive) and moved together with the reference
// while sorting. Only the reference survives the build.
struct Bvh::BuildPrimitive {
    Aabb bounds;
    Point3 centroid;
    PrimitiveRef ref;
};

namespace {

constexpr std::size_t max_index = std::numeric_limits<std::uint32_t>::max();

}  // namespace

void Bvh::build(std::span<const std::unique_ptr<Hittable>> objects,
                std::uint32_t max_leaf_size) {
    if (max_leaf_size == 0) {
        throw std::invalid_argument("BVH max_leaf_size must be positive");
    }

    nodes_.clear();
    primitives_.clear();
    object_count_ = objects.size();
    leaf_count_ = 0;
    max_depth_ = 0;
    max_leaf_size_ = max_leaf_size;

    if (objects.size() > max_index) {
        throw std::length_error("too many objects for a BVH");
    }

    // Flatten every object into its primitives: a mesh contributes one entry
    // per face, so the tree also subdivides the inside of meshes.
    std::vector<BuildPrimitive> build_primitives;
    for (std::size_t object = 0; object < objects.size(); ++object) {
        const Hittable& hittable = *objects[object];
        const std::size_t count = hittable.primitive_count();
        if (count > max_index || build_primitives.size() + count > max_index) {
            throw std::length_error("too many primitives for a BVH");
        }
        for (std::size_t index = 0; index < count; ++index) {
            const Aabb bounds = hittable.primitive_bounds(index);
            build_primitives.push_back(BuildPrimitive{
                .bounds = bounds,
                .centroid = bounds.centroid(),
                .ref = {static_cast<std::uint32_t>(object),
                        static_cast<std::uint32_t>(index)},
            });
        }
    }

    if (build_primitives.empty()) {
        return;
    }

    // A full binary tree with N leaves has 2N - 1 nodes, and there are at most
    // N leaves. Reserving keeps node indices and storage stable during build.
    nodes_.reserve(2 * build_primitives.size() - 1);
    nodes_.push_back(BvhNode{
        .bounds = {},
        .first_or_left = 0,
        .count = static_cast<std::uint32_t>(build_primitives.size()),
    });
    subdivide(0, build_primitives, 1);

    if (max_depth_ > bvh_max_depth) {
        throw std::runtime_error("BVH is deeper than the traversal stack");
    }

    primitives_.reserve(build_primitives.size());
    for (const BuildPrimitive& primitive : build_primitives) {
        primitives_.push_back(primitive.ref);
    }
}

void Bvh::subdivide(std::uint32_t node_index,
                    std::vector<BuildPrimitive>& primitives, int depth) {
    // Copy the fields out: a BvhNode& must not be held across push_back.
    const std::uint32_t first = nodes_[node_index].first_or_left;
    const std::uint32_t count = nodes_[node_index].count;

    Aabb bounds;
    Aabb centroid_bounds;
    for (std::uint32_t i = first; i < first + count; ++i) {
        bounds.expand(primitives[i].bounds);
        centroid_bounds.expand(primitives[i].centroid);
    }
    nodes_[node_index].bounds = bounds;
    max_depth_ = std::max(max_depth_, depth);

    // Split along the axis where the centroids are spread out the most. If
    // even that extent is zero, all centroids coincide and nothing can
    // separate them, so the node stays a leaf whatever its size.
    const std::size_t axis = centroid_bounds.longest_axis();
    if (count <= max_leaf_size_ || centroid_bounds.extent(axis) == 0.0) {
        ++leaf_count_;
        return;
    }

    // Median split by count: both halves are always non-empty, so the tree is
    // balanced. nth_element only partitions around the median, O(n).
    const std::uint32_t half = count / 2;
    const auto begin = primitives.begin() + first;
    std::nth_element(begin, begin + half, begin + count,
                     [axis](const BuildPrimitive& lhs, const BuildPrimitive& rhs) {
                         return lhs.centroid[axis] < rhs.centroid[axis];
                     });

    const auto left = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(BvhNode{.bounds = {}, .first_or_left = first, .count = half});
    nodes_.push_back(BvhNode{
        .bounds = {}, .first_or_left = first + half, .count = count - half});
    nodes_[node_index].first_or_left = left;
    nodes_[node_index].count = 0;

    subdivide(left, primitives, depth + 1);
    subdivide(left + 1, primitives, depth + 1);
}

HitRecord Bvh::intersect(std::span<const std::unique_ptr<Hittable>> objects,
                         const Ray& ray, double t_min, double t_max,
                         TraversalCounters& counters) const noexcept {
    assert(objects.size() == object_count_);
    HitRecord closest;
    if (nodes_.empty()) {
        return closest;
    }

    // 1/direction once per ray, reused for every box test.
    const RayInv inv{ray};

    // Counted in locals (registers) and written to memory once per ray.
    std::uint64_t aabb_tests = 1;
    std::uint64_t primitive_tests = 0;

    const double t_root = intersect_aabb(nodes_[0].bounds, inv, t_min, t_max);
    if (t_root == Aabb::infinity) {
        counters += TraversalCounters{.aabb_tests = aabb_tests, .primitive_tests = 0};
        return closest;
    }

    // Each entry remembers where the ray enters the node's box. The box was
    // hit when the entry was pushed, and since then t_max can only have
    // shrunk, so re-testing it reduces to t_entry < t_max: one comparison.
    struct StackEntry {
        std::uint32_t node;
        double t_entry;
    };

    // Explicit stack instead of recursion: no call overhead in the hot loop,
    // and the same loop works on the GPU. Each visited level leaves at most
    // one waiting sibling, so the stack never holds more entries than the
    // tree is deep.
    StackEntry stack[bvh_max_depth];
    int size = 0;
    stack[size++] = {0, t_root};

    while (size > 0) {
        const StackEntry entry = stack[--size];
        // Hits are accepted in [t_min, t_max), so a box entered at or beyond
        // the closest hit cannot contain a closer one.
        if (entry.t_entry >= t_max) {
            continue;
        }
        const BvhNode& node = nodes_[entry.node];

        if (node.is_leaf()) {
            const std::uint32_t end = node.first_or_left + node.count;
            for (std::uint32_t i = node.first_or_left; i < end; ++i) {
                const PrimitiveRef ref = primitives_[i];
                ++primitive_tests;
                const HitRecord hit = objects[ref.object]->intersect_primitive(
                    ref.index, ray, t_min, t_max);
                if (hit.hit) {
                    // Boxes overlap, so a farther node may still be waiting:
                    // keep going, but drop everything beyond this hit.
                    closest = hit;
                    t_max = hit.t;
                }
            }
            continue;
        }

        // Test both children before pushing, so the nearer one can be visited
        // first: an early near hit shrinks t_max and culls the farther one.
        const std::uint32_t left = node.first_or_left;
        const std::uint32_t right = left + 1;
        const double t_left = intersect_aabb(nodes_[left].bounds, inv, t_min, t_max);
        const double t_right = intersect_aabb(nodes_[right].bounds, inv, t_min, t_max);
        aabb_tests += 2;

        const bool hit_left = t_left != Aabb::infinity;
        const bool hit_right = t_right != Aabb::infinity;
        assert(size + 2 <= bvh_max_depth);
        if (hit_left && hit_right) {
            // Farther first, nearer last: the stack pops the nearer one next.
            // On a tie the left child goes first, so the order is deterministic.
            if (t_left <= t_right) {
                stack[size++] = {right, t_right};
                stack[size++] = {left, t_left};
            } else {
                stack[size++] = {left, t_left};
                stack[size++] = {right, t_right};
            }
        } else if (hit_left) {
            stack[size++] = {left, t_left};
        } else if (hit_right) {
            stack[size++] = {right, t_right};
        }
    }

    counters += TraversalCounters{.aabb_tests = aabb_tests,
                                  .primitive_tests = primitive_tests};
    return closest;
}

std::span<const BvhNode> Bvh::nodes() const noexcept {
    return nodes_;
}

std::span<const PrimitiveRef> Bvh::primitives() const noexcept {
    return primitives_;
}

std::size_t Bvh::leaf_count() const noexcept {
    return leaf_count_;
}

int Bvh::max_depth() const noexcept {
    return max_depth_;
}

std::uint32_t Bvh::max_leaf_size() const noexcept {
    return max_leaf_size_;
}

}  // namespace pathtracer
