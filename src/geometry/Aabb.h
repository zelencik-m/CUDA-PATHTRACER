#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

#include "geometry/Ray.h"

namespace pathtracer {

// Default-constructed box is empty.
struct Aabb {
    static constexpr double infinity = std::numeric_limits<double>::infinity();

    std::array<double, 3> min{infinity, infinity, infinity};
    std::array<double, 3> max{-infinity, -infinity, -infinity};

    // Inline: the BVH builder calls these several times per primitive per tree
    // level. std::min(a, b) is `b < a ? b : a`, the same result as the old
    // `if (b < a) a = b;`, NaN included, and compiles to branchless fmin/fmax.
    void expand(const Point3& point) noexcept {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            min[axis] = std::min(min[axis], point[axis]);
            max[axis] = std::max(max[axis], point[axis]);
        }
    }
    void expand(const Aabb& other) noexcept {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            min[axis] = std::min(min[axis], other.min[axis]);
            max[axis] = std::max(max[axis], other.max[axis]);
        }
    }

    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] bool contains(const Aabb& other) const noexcept;
    [[nodiscard]] Point3 centroid() const noexcept;
    [[nodiscard]] double extent(std::size_t axis) const noexcept;
    // Ties go to the lower axis.
    [[nodiscard]] std::size_t longest_axis() const noexcept;
    [[nodiscard]] double surface_area() const noexcept;
};

// Ray data precomputed for the slab test.
struct RayInv {
    explicit RayInv(const Ray& ray) noexcept;

    std::array<double, 3> origin;
    std::array<double, 3> inv_dir;
    std::array<bool, 3> negative;
};

// Returns the entry distance clipped to [t_min, t_max], or infinity on a miss.
// NaN from 0 * inf fails both comparisons and is ignored; <= keeps flat boxes.
// `Box` is anything with indexable min and max: an Aabb, or a BvhNode, whose
// float bounds are widened to double so the test itself is the same.
template <typename Box>
[[nodiscard]] inline double intersect_aabb(
    const Box& box, const RayInv& ray, double t_min, double t_max) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double box_min = box.min[axis];
        const double box_max = box.max[axis];
        const double near_plane = ray.negative[axis] ? box_max : box_min;
        const double far_plane = ray.negative[axis] ? box_min : box_max;
        const double t_near = (near_plane - ray.origin[axis]) * ray.inv_dir[axis];
        const double t_far = (far_plane - ray.origin[axis]) * ray.inv_dir[axis];
        t_min = t_near > t_min ? t_near : t_min;
        t_max = t_far < t_max ? t_far : t_max;
    }
    return t_min <= t_max ? t_min : Aabb::infinity;
}

}  // namespace pathtracer
