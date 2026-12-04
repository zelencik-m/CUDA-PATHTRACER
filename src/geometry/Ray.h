#pragma once

#include "math/Vec3.h"

namespace pathtracer {

class Ray {
public:
    Ray() = default;
    Ray(const Point3& origin, const Vec3& direction);

    [[nodiscard]] const Point3& origin() const noexcept;
    [[nodiscard]] const Vec3& direction() const noexcept;

    [[nodiscard]] Point3 at(double t) const noexcept;

private:
    Point3 origin_{};
    Vec3 direction_{};
};

// Definitions are in the header so every translation unit can inline them.

inline Ray::Ray(const Point3& origin, const Vec3& direction)
    : origin_(origin), direction_(direction) {}

inline const Point3& Ray::origin() const noexcept {
    return origin_;
}

inline const Vec3& Ray::direction() const noexcept {
    return direction_;
}

inline Point3 Ray::at(double t) const noexcept {
    return origin_ + t * direction_;
}

}  // namespace pathtracer
