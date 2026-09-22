#pragma once

#include <cstdint>
#include <random>

namespace pathtracer {

class Sampler {
public:
    explicit Sampler(std::uint32_t seed)
        : generator_{seed} {}

    // Uniform sample in [0, 1).
    [[nodiscard]] double next_1d() {
        return distribution_(generator_);
    }

private:
    std::mt19937 generator_;
    std::uniform_real_distribution<double> distribution_{0.0, 1.0};
};

}  // namespace pathtracer