#pragma once

#include <cstdint>
#include <random>

#include "math/Vec3.h"

namespace pathtracer {

class Sampler {
public:
    explicit Sampler(std::uint32_t seed)
        : generator_{seed} {}

    // Uniform sample in [0, 1).
    [[nodiscard]] double next_1d() {
        return distribution_(generator_);
    }

    // Returns a unit direction distributed with probability cos(theta) / pi
    // over the hemisphere around normal.
    [[nodiscard]] Vec3 sample_cosine_hemisphere(const Vec3& normal);

private:
    std::mt19937 generator_;
    std::uniform_real_distribution<double> distribution_{0.0, 1.0};
};

}  // namespace pathtracer
