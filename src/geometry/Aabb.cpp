#include "geometry/Aabb.h"

namespace pathtracer {

void Aabb::expand(const Point3& point) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double value = point[axis];
        if (value < min[axis]) min[axis] = value;
        if (value > max[axis]) max[axis] = value;
    }
}

void Aabb::expand(const Aabb& other) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (other.min[axis] < min[axis]) min[axis] = other.min[axis];
        if (other.max[axis] > max[axis]) max[axis] = other.max[axis];
    }
}

bool Aabb::empty() const noexcept {
    return min[0] > max[0] || min[1] > max[1] || min[2] > max[2];
}

bool Aabb::contains(const Aabb& other) const noexcept {
    if (other.empty()) {
        return true;
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (other.min[axis] < min[axis] || other.max[axis] > max[axis]) {
            return false;
        }
    }
    return true;
}

Point3 Aabb::centroid() const noexcept {
    return Point3{0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]),
                  0.5 * (min[2] + max[2])};
}

double Aabb::extent(std::size_t axis) const noexcept {
    return empty() ? 0.0 : max[axis] - min[axis];
}

std::size_t Aabb::longest_axis() const noexcept {
    std::size_t best = 0;
    for (std::size_t axis = 1; axis < 3; ++axis) {
        if (extent(axis) > extent(best)) {
            best = axis;
        }
    }
    return best;
}

double Aabb::surface_area() const noexcept {
    if (empty()) {
        return 0.0;
    }
    const double dx = max[0] - min[0];
    const double dy = max[1] - min[1];
    const double dz = max[2] - min[2];
    return 2.0 * (dx * dy + dy * dz + dz * dx);
}

RayInv::RayInv(const Ray& ray) noexcept {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        origin[axis] = ray.origin()[axis];
        inv_dir[axis] = 1.0 / ray.direction()[axis];
        negative[axis] = inv_dir[axis] < 0.0;
    }
}

}  // namespace pathtracer
