#include "accel/Bvh.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pathtracer {

float round_down_to_float(double value) noexcept {
    const float rounded = static_cast<float>(value);
    return rounded > value
        ? std::nextafter(rounded, -std::numeric_limits<float>::infinity())
        : rounded;
}

float round_up_to_float(double value) noexcept {
    const float rounded = static_cast<float>(value);
    return rounded < value
        ? std::nextafter(rounded, std::numeric_limits<float>::infinity())
        : rounded;
}

void BvhNode::set_bounds(const Aabb& box) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        min[axis] = round_down_to_float(box.min[axis]);
        max[axis] = round_up_to_float(box.max[axis]);
    }
}

Aabb BvhNode::bounds() const noexcept {
    Aabb box;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        box.min[axis] = min[axis];
        box.max[axis] = max[axis];
    }
    return box;
}

struct Bvh::BuildPrimitive {
    Aabb bounds;
    Point3 centroid;
    PrimitiveRef ref;
};

namespace {

constexpr std::size_t max_index = std::numeric_limits<std::uint32_t>::max();

// Binned SAH (Wald 2007): centroids are sorted into equal-width bins along the
// longest centroid axis, and only the planes between bins are evaluated.
constexpr std::uint32_t sah_bin_count = 16;
// Relative cost of one traversal step and one primitive test.
constexpr double sah_traversal_cost = 1.0;
constexpr double sah_intersection_cost = 1.0;

int ceil_log2(std::uint32_t n) {
    int result = 0;
    while ((std::uint64_t{1} << result) < n) {
        ++result;
    }
    return result;
}

// Used both for binning and for partitioning, so a primitive always lands on
// the side of the split that its bin was counted on.
std::uint32_t sah_bin(double centroid, double min, double scale) {
    const auto bin = static_cast<std::uint32_t>((centroid - min) * scale);
    return std::min(bin, sah_bin_count - 1);
}

}  // namespace

void Bvh::build(const GeometryView& geometry, std::uint32_t max_leaf_size) {
    if (max_leaf_size == 0) {
        throw std::invalid_argument("BVH max_leaf_size must be positive");
    }

    nodes_.clear();
    primitives_.clear();
    sphere_count_ = geometry.spheres.size();
    triangle_count_ = geometry.triangles.size();
    leaf_count_ = 0;
    max_depth_ = 0;
    max_leaf_size_ = max_leaf_size;

    if (geometry.primitive_count() > max_index) {
        throw std::length_error("too many primitives for a BVH");
    }

    std::vector<BuildPrimitive> build_primitives;
    build_primitives.reserve(geometry.primitive_count());
    const auto add = [&](PrimitiveKind kind, std::size_t count) {
        for (std::size_t index = 0; index < count; ++index) {
            const PrimitiveRef ref{kind, static_cast<std::uint32_t>(index)};
            const Aabb bounds = primitive_bounds(geometry, ref);
            build_primitives.push_back(BuildPrimitive{
                .bounds = bounds,
                .centroid = bounds.centroid(),
                .ref = ref,
            });
        }
    };
    add(PrimitiveKind::sphere, geometry.spheres.size());
    add(PrimitiveKind::triangle, geometry.triangles.size());

    if (build_primitives.empty()) {
        return;
    }

    // Upper bound on node count: 2N - 1.
    nodes_.reserve(2 * build_primitives.size() - 1);
    nodes_.push_back(BvhNode{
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
    // No references into nodes_: push_back below may reallocate.
    const std::uint32_t first = nodes_[node_index].first_or_left;
    const std::uint32_t count = nodes_[node_index].count;

    Aabb bounds;
    Aabb centroid_bounds;
    for (std::uint32_t i = first; i < first + count; ++i) {
        bounds.expand(primitives[i].bounds);
        centroid_bounds.expand(primitives[i].centroid);
    }
    // The build works on exact double boxes; only the stored copy is rounded.
    nodes_[node_index].set_bounds(bounds);
    max_depth_ = std::max(max_depth_, depth);

    const std::size_t axis = centroid_bounds.longest_axis();
    const double extent = centroid_bounds.extent(axis);
    // Coincident centroids cannot be split.
    if (count == 1 || extent == 0.0) {
        ++leaf_count_;
        return;
    }

    const auto begin = primitives.begin() + first;
    std::uint32_t split = 0;  // primitives in the left child

    // SAH splits can make the tree unbalanced. Use them only while a median
    // subtree below this node would still fit within bvh_max_depth.
    if (depth + ceil_log2(count) < bvh_max_depth) {
        struct Bin {
            Aabb bounds;
            std::uint32_t count{0};
        };
        std::array<Bin, sah_bin_count> bins{};
        const double min = centroid_bounds.min[axis];
        const double scale = sah_bin_count / extent;
        for (std::uint32_t i = first; i < first + count; ++i) {
            Bin& bin = bins[sah_bin(primitives[i].centroid[axis], min, scale)];
            bin.bounds.expand(primitives[i].bounds);
            ++bin.count;
        }

        // Plane p lies between bins p and p + 1. Sweep from the right to get
        // the area and count right of each plane, then from the left.
        constexpr std::uint32_t plane_count = sah_bin_count - 1;
        std::array<double, plane_count> right_area{};
        std::array<std::uint32_t, plane_count> right_count{};
        Aabb right_bounds;
        std::uint32_t right_total = 0;
        for (std::uint32_t p = plane_count; p > 0; --p) {
            right_bounds.expand(bins[p].bounds);
            right_total += bins[p].count;
            right_area[p - 1] = right_bounds.surface_area();
            right_count[p - 1] = right_total;
        }

        // Costs are multiplied by the node's surface area, which turns the
        // hit probabilities SA(child) / SA(node) into plain areas.
        const double node_area = bounds.surface_area();
        double best_cost = std::numeric_limits<double>::infinity();
        std::uint32_t best_plane = plane_count;
        Aabb left_bounds;
        std::uint32_t left_total = 0;
        for (std::uint32_t p = 0; p < plane_count; ++p) {
            left_bounds.expand(bins[p].bounds);
            left_total += bins[p].count;
            if (left_total == 0 || right_count[p] == 0) {
                continue;
            }
            const double cost = sah_traversal_cost * node_area
                + sah_intersection_cost
                      * (left_bounds.surface_area() * left_total
                         + right_area[p] * right_count[p]);
            if (cost < best_cost) {
                best_cost = cost;
                best_plane = p;
            }
        }

        // Nodes above max_leaf_size are always split; smaller ones become a
        // leaf when testing all their primitives is cheaper than splitting.
        const double leaf_cost = sah_intersection_cost * count * node_area;
        if (count <= max_leaf_size_ && leaf_cost <= best_cost) {
            ++leaf_count_;
            return;
        }

        if (best_plane < plane_count) {
            const auto middle = std::partition(
                begin, begin + count, [&](const BuildPrimitive& primitive) {
                    return sah_bin(primitive.centroid[axis], min, scale) <= best_plane;
                });
            split = static_cast<std::uint32_t>(middle - begin);
        }
    }

    // Median split: past the depth budget, or if SAH found no plane with
    // primitives on both sides (for example non-finite costs).
    if (split == 0 || split == count) {
        if (count <= max_leaf_size_) {
            ++leaf_count_;
            return;
        }
        split = count / 2;
        std::nth_element(begin, begin + split, begin + count,
                         [axis](const BuildPrimitive& lhs, const BuildPrimitive& rhs) {
                             return lhs.centroid[axis] < rhs.centroid[axis];
                         });
    }

    const auto left = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(BvhNode{.first_or_left = first, .count = split});
    nodes_.push_back(BvhNode{.first_or_left = first + split, .count = count - split});
    nodes_[node_index].first_or_left = left;
    nodes_[node_index].count = 0;

    subdivide(left, primitives, depth + 1);
    subdivide(left + 1, primitives, depth + 1);
}

HitRecord Bvh::intersect(const GeometryView& geometry,
                         const Ray& ray, double t_min, double t_max,
                         TraversalCounters& counters) const noexcept {
    assert(geometry.spheres.size() == sphere_count_);
    assert(geometry.triangles.size() == triangle_count_);
    assert(geometry.triangle_transforms.size() == triangle_count_);
    if (nodes_.empty()) {
        return {};
    }

    const RayInv inv{ray};

    std::uint64_t aabb_tests = 1;
    std::uint64_t primitive_tests = 0;

    const double t_root = intersect_aabb(nodes_[0], inv, t_min, t_max);
    if (t_root == Aabb::infinity) {
        counters += TraversalCounters{.aabb_tests = aabb_tests, .primitive_tests = 0};
        return {};
    }

    // Only the distance and the primitive while searching; the hit record is
    // built once, after traversal. t_max shrinks to the closest hit so far.
    PrimitiveRef closest{};
    bool found = false;

    struct StackEntry {
        std::uint32_t node;
        double t_entry;
    };

    StackEntry stack[bvh_max_depth];
    int size = 0;
    stack[size++] = {0, t_root};

    while (size > 0) {
        const StackEntry entry = stack[--size];
        // Entered beyond the closest hit so far.
        if (entry.t_entry >= t_max) {
            continue;
        }
        const BvhNode& node = nodes_[entry.node];

        if (node.is_leaf()) {
            const std::uint32_t end = node.first_or_left + node.count;
            for (std::uint32_t i = node.first_or_left; i < end; ++i) {
                const PrimitiveRef ref = primitives_[i];
                ++primitive_tests;
                const double t = intersect_primitive(geometry, ref, ray, t_min, t_max);
                if (t != no_hit) {
                    closest = ref;
                    found = true;
                    t_max = t;
                }
            }
            continue;
        }

        const std::uint32_t left = node.first_or_left;
        const std::uint32_t right = left + 1;
        const double t_left = intersect_aabb(nodes_[left], inv, t_min, t_max);
        const double t_right = intersect_aabb(nodes_[right], inv, t_min, t_max);
        aabb_tests += 2;

        const bool hit_left = t_left != Aabb::infinity;
        const bool hit_right = t_right != Aabb::infinity;
        assert(size + 2 <= bvh_max_depth);
        if (hit_left && hit_right) {
            // Push the nearer child last so it is visited first.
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
    return found ? make_hit_record(geometry, closest, ray, t_max) : HitRecord{};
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
