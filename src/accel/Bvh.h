#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "accel/TraversalCounters.h"
#include "geometry/Aabb.h"
#include "geometry/Hittable.h"

namespace pathtracer {

struct PrimitiveRef {
    std::uint32_t object{0};
    std::uint32_t index{0};
};

struct BvhNode {
    Aabb bounds;
    // Leaf: first primitive index. Interior: left child; right child is left + 1.
    std::uint32_t first_or_left{0};
    // 0 for interior nodes.
    std::uint32_t count{0};

    [[nodiscard]] bool is_leaf() const noexcept { return count > 0; }
};
static_assert(sizeof(BvhNode) == 56);

// Traversal stack size; deeper trees are rejected by build().
inline constexpr int bvh_max_depth = 64;

// Binned-SAH BVH over the primitives of a list of objects.
class Bvh {
public:
    // Nodes with more than max_leaf_size primitives are always split (except
    // for coincident centroids); smaller nodes become leaves when the surface
    // area heuristic says testing their primitives is cheaper than splitting.
    void build(std::span<const std::unique_ptr<Hittable>> objects,
               std::uint32_t max_leaf_size = 4);

    // `objects` must be the list the BVH was built from.
    [[nodiscard]] HitRecord intersect(
        std::span<const std::unique_ptr<Hittable>> objects, const Ray& ray,
        double t_min, double t_max, TraversalCounters& counters) const noexcept;

    // nodes()[0] is the root.
    [[nodiscard]] std::span<const BvhNode> nodes() const noexcept;
    [[nodiscard]] std::span<const PrimitiveRef> primitives() const noexcept;
    [[nodiscard]] std::size_t leaf_count() const noexcept;
    // Counted in nodes; a single root has depth 1.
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
