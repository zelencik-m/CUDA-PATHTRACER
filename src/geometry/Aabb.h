#pragma once

#include <array>
#include <cstddef>
#include <limits>

#include "geometry/Ray.h"

namespace pathtracer {

// Axis-aligned bounding box. The default box is empty (min = +inf,
// max = -inf), so expanding it by a point gives a zero-size box at that point.
// Bounds are plain doubles so the slab test can read them without calls into
// Vec3.cpp.
struct Aabb {
    static constexpr double infinity = std::numeric_limits<double>::infinity();

    std::array<double, 3> min{infinity, infinity, infinity};
    std::array<double, 3> max{-infinity, -infinity, -infinity};

    void expand(const Point3& point) noexcept;
    void expand(const Aabb& other) noexcept;

    [[nodiscard]] bool empty() const noexcept;
    // An empty box is contained in every box.
    [[nodiscard]] bool contains(const Aabb& other) const noexcept;
    // Only meaningful for a non-empty box.
    [[nodiscard]] Point3 centroid() const noexcept;
    // 0 for an empty box.
    [[nodiscard]] double extent(std::size_t axis) const noexcept;
    // Ties go to the lower axis, so BVH builds are deterministic.
    [[nodiscard]] std::size_t longest_axis() const noexcept;
    // 0 for an empty box. Used by the SAH builder later.
    [[nodiscard]] double surface_area() const noexcept;
};

// Per-ray data for the slab test, computed once per ray and reused for every
// box. A zero direction component gives 1/0 = +inf or 1/-0 = -inf, which the
// slab test handles without a branch.
struct RayInv {
    explicit RayInv(const Ray& ray) noexcept;

    std::array<double, 3> origin;
    std::array<double, 3> inv_dir;
    // Sign of the direction per axis: decides which box plane is entered first.
    std::array<bool, 3> negative;
};

// Slab test. Returns the distance at which the ray enters the box, clipped to
// [t_min, t_max], or +infinity if the ray misses the box within that interval.
// A ray that starts inside the box enters at t_min.
//
// A box test may report a false hit (costs time) but never a false miss (loses
// geometry):
// - The final comparison is <=, so zero-thickness boxes are hit.
// - An origin exactly on a box plane with a zero direction component gives
//   0 * inf = NaN. Comparisons with NaN are false, so that axis adds no
//   constraint. Choosing the near/far plane from the direction sign, instead of
//   swapping t0/t1 by comparison, keeps the NaN where it is ignored.
//
// Defined inline here rather than in Aabb.cpp: it runs for every BVH node a ray
// visits, and the compiler can only inline it where the body is visible.
[[nodiscard]] inline double intersect_aabb(
    const Aabb& box, const RayInv& ray, double t_min, double t_max) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double near_plane = ray.negative[axis] ? box.max[axis] : box.min[axis];
        const double far_plane = ray.negative[axis] ? box.min[axis] : box.max[axis];
        const double t_near = (near_plane - ray.origin[axis]) * ray.inv_dir[axis];
        const double t_far = (far_plane - ray.origin[axis]) * ray.inv_dir[axis];
        t_min = t_near > t_min ? t_near : t_min;
        t_max = t_far < t_max ? t_far : t_max;
    }
    return t_min <= t_max ? t_min : Aabb::infinity;
}

}  // namespace pathtracer
