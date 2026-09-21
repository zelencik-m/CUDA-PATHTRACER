#include "geometry/Ray.h"

namespace pathtracer {

    Ray::Ray(const Point3& origin, const Vec3& direction)
        : origin_(origin), direction_(direction) {}

    const Point3& Ray::origin() const noexcept {
        return origin_;
    }

    const Vec3& Ray::direction() const noexcept {
        return direction_;
    }

    Point3 Ray::at(double t) const noexcept {
        return origin_ + t * direction_;
    }

}