#include "rendering/Sampler.h"

#include <cmath>
#include <numbers>

namespace pathtracer {

Sampler Sampler::for_sample(
    std::uint32_t seed, std::uint32_t pixel_index, std::uint32_t sample_index) noexcept {
    // Unique per (pixel, sample). Widen before shifting: a 32-bit << 32 is undefined.
    const std::uint64_t key = (std::uint64_t{pixel_index} << 32u) | sample_index;
    return Sampler{mix64(key ^ mix64(seed))};
}

Vec3 Sampler::sample_cosine_hemisphere(const Vec3& normal) {
    const double u1 = next_1d();
    const double u2 = next_1d();

    const double radius = std::sqrt(u1);
    const double phi = 2.0 * std::numbers::pi * u2;
    const double local_x = radius * std::cos(phi);
    const double local_y = radius * std::sin(phi);
    const double local_z = std::sqrt(1.0 - u1);

    // Pick an axis that is not nearly parallel to the normal, then construct
    // an orthonormal frame whose local +z axis is the surface normal.
    const Vec3 helper = std::abs(normal.x()) > 0.9
        ? Vec3{0.0, 1.0, 0.0}
        : Vec3{1.0, 0.0, 0.0};
    const Vec3 tangent = normalize(cross(helper, normal));
    const Vec3 bitangent = cross(normal, tangent);

    return local_x * tangent + local_y * bitangent + local_z * normal;
}

}  // namespace pathtracer
