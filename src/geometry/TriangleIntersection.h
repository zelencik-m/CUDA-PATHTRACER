#pragma once

#include <optional>

#include "geometry/Ray.h"

namespace pathtracer {

// Shared two-sided Moller-Trumbore solve used by triangles and triangle meshes.
[[nodiscard]] std::optional<double> intersect_triangle(
    const Ray& ray, double t_min, double t_max,
    const Point3& a, const Point3& b, const Point3& c) noexcept;

// Validate the vertices and return a unit normal, or throw for invalid area.
[[nodiscard]] Vec3 triangle_normal(
    const Point3& a, const Point3& b, const Point3& c);

}  // namespace pathtracer
