#include <cassert>
#include <cmath>
#include <stdexcept>

#include "math/Vec3.h"

namespace {

bool approximately_equal(double lhs, double rhs, double tolerance = 1e-12) {
    return std::abs(lhs - rhs) <= tolerance;
}

}  // namespace

int main() {
    using pathtracer::Vec3;

    const Vec3 first{1.0, 2.0, 3.0};
    const Vec3 second{4.0, 5.0, 6.0};

    assert(first + second == Vec3(5.0, 7.0, 9.0));
    assert(second - first == Vec3(3.0, 3.0, 3.0));
    assert(pathtracer::dot(first, second) == 32.0);
    assert(pathtracer::cross(first, second) == Vec3(-3.0, 6.0, -3.0));
    assert(approximately_equal(Vec3{3.0, 4.0, 0.0}.length(), 5.0));

    const Vec3 reflected = pathtracer::reflect(
        pathtracer::normalize(Vec3{1.0, -1.0, 0.0}),
        Vec3{0.0, 1.0, 0.0});
    const Vec3 expected_reflection =
        pathtracer::normalize(Vec3{1.0, 1.0, 0.0});
    assert((reflected - expected_reflection).length() < 1e-12);

    const Vec3 refracted = pathtracer::refract(
        pathtracer::normalize(Vec3{0.5, -std::sqrt(3.0) / 2.0, 0.0}),
        Vec3{0.0, 1.0, 0.0},
        1.0 / 1.5);
    const double expected_sine = 1.0 / 3.0;
    assert(approximately_equal(refracted.x(), expected_sine));
    assert(approximately_equal(
        refracted.y(), -std::sqrt(1.0 - expected_sine * expected_sine)));
    assert(approximately_equal(refracted.z(), 0.0));
    assert(approximately_equal(refracted.length(), 1.0));

    const Vec3 normalized = Vec3{0.0, 3.0, 4.0}.normalized();
    assert(approximately_equal(normalized.x(), 0.0));
    assert(approximately_equal(normalized.y(), 0.6));
    assert(approximately_equal(normalized.z(), 0.8));

    bool zero_normalization_threw = false;
    try {
        static_cast<void>(Vec3{}.normalized());
    } catch (const std::domain_error&) {
        zero_normalization_threw = true;
    }
    assert(zero_normalization_threw);
}
