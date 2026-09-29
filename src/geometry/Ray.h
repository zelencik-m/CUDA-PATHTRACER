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

}  // namespace pathtracer
