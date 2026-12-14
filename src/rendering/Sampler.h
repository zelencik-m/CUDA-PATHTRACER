#pragma once

#include <cstdint>

#include "math/Vec3.h"
#include "rendering/Pcg32.h"

namespace pathtracer {

// CPU sampler: the shared PCG32 (Pcg32.h) plus double-precision helpers.
class Sampler {
public:
    // Seeds exactly like the reference implementation (pcg32_srandom_r), so the
    // output can be tested against it. initseq selects one of 2^63 streams.
    explicit Sampler(std::uint64_t initstate, std::uint64_t initseq = 0) noexcept
        : rng_{pcg32_seed(initstate, initseq)} {}

    // An independent sequence for one camera sample. Depends only on its
    // arguments, so results do not depend on the order samples are computed in.
    [[nodiscard]] static Sampler for_sample(
        std::uint32_t seed, std::uint32_t pixel_index, std::uint32_t sample_index) noexcept {
        return Sampler{pcg32_for_sample(seed, pixel_index, sample_index)};
    }

    // Uniform 32-bit value. Inline: it is called on every bounce.
    [[nodiscard]] std::uint32_t next_u32() noexcept { return pcg32_next(rng_); }

    // Uniform sample in [0, 1) with 32 bits of resolution; never returns 1.0.
    [[nodiscard]] double next_1d() noexcept {
        return static_cast<double>(next_u32()) * 0x1p-32;
    }

    // Returns a unit direction distributed with probability cos(theta) / pi
    // over the hemisphere around normal.
    [[nodiscard]] Vec3 sample_cosine_hemisphere(const Vec3& normal);

private:
    // Wraps an already-seeded generator; the public constructor would seed again.
    explicit Sampler(Pcg32 rng) noexcept : rng_{rng} {}

    Pcg32 rng_;
};

}  // namespace pathtracer
