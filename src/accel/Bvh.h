#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "geometry/Aabb.h"
#include "geometry/Hittable.h"

namespace pathtracer {

// Identifies one primitive: objects[object]->intersect_primitive(index, ...).
struct PrimitiveRef {
    std::uint32_t object{0};
    std::uint32_t index{0};
};

// One node of the flat BVH. Children are stored as an adjacent pair, so an
// interior node needs only the index of its left child.
struct BvhNode {
    Aabb bounds;
    // Leaf: index of the first primitive in Bvh::primitives().
    // Interior: index of the left child; the right child is left + 1.
    std::uint32_t first_or_left{0};
    // Number of primitives in a leaf; 0 marks an interior node.
    std::uint32_t count{0};

    [[nodiscard]] bool is_leaf() const noexcept { return count > 0; }
};
static_assert(sizeof(BvhNode) == 56, "48 bytes of bounds + two 32-bit indices");

// Work done by traversal, for "tests per ray" statistics.
struct TraversalCounters {
    std::uint64_t aabb_tests{0};
    std::uint64_t primitive_tests{0};
};

// Traversal uses a fixed-size stack, so the builder refuses deeper trees.
inline constexpr int bvh_max_depth = 64;

// Bounding volume hierarchy over every primitive (sphere, triangle, mesh face)
// of a list of objects, built with median splits. Stores indices only, so the
// tree is two flat arrays that can be copied as-is (e.g. to the GPU).
class Bvh {
public:
    // Builds over every primitive of every object, replacing any previous tree.
    // The objects must outlive the BVH's use and must not change after the build.
    void build(std::span<const std::unique_ptr<Hittable>> objects,
               std::uint32_t max_leaf_size = 4);

    // Closest hit in [t_min, t_max) over all primitives, or hit == false.
    // `objects` must be the same list the BVH was built from. Returns exactly
    // what brute force over the same objects returns, except that among hits
    // at an identical t a different primitive may win.
    [[nodiscard]] HitRecord intersect(
        std::span<const std::unique_ptr<Hittable>> objects, const Ray& ray,
        double t_min, double t_max, TraversalCounters& counters) const noexcept;

    // Empty for a scene without primitives; otherwise nodes()[0] is the root.
    [[nodiscard]] std::span<const BvhNode> nodes() const noexcept;
    // Leaf ranges index into this array.
    [[nodiscard]] std::span<const PrimitiveRef> primitives() const noexcept;
    [[nodiscard]] std::size_t leaf_count() const noexcept;
    // Number of nodes on the longest root-to-leaf path; a lone root is 1.
    [[nodiscard]] int max_depth() const noexcept;
    [[nodiscard]] std::uint32_t max_leaf_size() const noexcept;

private:
    struct BuildPrimitive;

    void subdivide(std::uint32_t node_index,
                   std::vector<BuildPrimitive>& primitives, int depth);

    std::vector<BvhNode> nodes_;
    std::vector<PrimitiveRef> primitives_;
    std::size_t object_count_{0};
    std::size_t leaf_count_{0};
    int max_depth_{0};
    std::uint32_t max_leaf_size_{4};
};

}  // namespace pathtracer
