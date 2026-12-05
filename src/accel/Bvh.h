#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "accel/TraversalCounters.h"
#include "geometry/Aabb.h"
#include "geometry/Geometry.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

// Nearest float at or below / at or above `value`. A plain cast rounds to the
// nearest float, which may lie on the wrong side.
[[nodiscard]] float round_down_to_float(double value) noexcept;
[[nodiscard]] float round_up_to_float(double value) noexcept;

// 32 bytes, so a 128-byte cache line holds four nodes (56 with double bounds).
// Bounds are stored as floats rounded outward: the box always contains the
// exact one, so traversal can only visit extra nodes, never miss geometry.
struct BvhNode {
    std::array<float, 3> min{};
    // Leaf: first primitive index. Interior: left child; right child is left + 1.
    std::uint32_t first_or_left{0};
    std::array<float, 3> max{};
    // 0 for interior nodes.
    std::uint32_t count{0};

    void set_bounds(const Aabb& box) noexcept;
    // Exact: every float is a double.
    [[nodiscard]] Aabb bounds() const noexcept;
    [[nodiscard]] bool is_leaf() const noexcept { return count > 0; }
};
static_assert(sizeof(BvhNode) == 32);

// Traversal stack size; deeper trees are rejected by build().
inline constexpr int bvh_max_depth = 64;

// Binned-SAH BVH over all primitives of a GeometryView.
class Bvh {
public:
    // Nodes with more than max_leaf_size primitives are always split (except
    // for coincident centroids); smaller nodes become leaves when the surface
    // area heuristic says testing their primitives is cheaper than splitting.
    //
    // With threads > 1, subtrees near the root are built in parallel. The
    // result is identical to the serial build, node for node.
    void build(const GeometryView& geometry, std::uint32_t max_leaf_size = 4,
               int threads = 1);

    // `geometry` must hold the same primitives the BVH was built from.
    [[nodiscard]] HitRecord intersect(
        const GeometryView& geometry, const Ray& ray,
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
    // Counted per task while building, then summed.
    struct BuildStats {
        std::size_t leaf_count{0};
        int max_depth{0};
    };

    // Splits nodes[node_index] and appends its descendants to `nodes`.
    // Builds the two child subtrees in parallel while parallel_levels > 0.
    void subdivide(std::vector<BvhNode>& nodes, std::uint32_t node_index,
                   std::vector<BuildPrimitive>& primitives, int depth,
                   int parallel_levels, BuildStats& stats) const;

    std::vector<BvhNode> nodes_;
    std::vector<PrimitiveRef> primitives_;
    std::size_t sphere_count_{0};
    std::size_t triangle_count_{0};
    std::size_t leaf_count_{0};
    int max_depth_{0};
    std::uint32_t max_leaf_size_{4};
};

}  // namespace pathtracer
