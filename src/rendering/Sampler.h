#pragma once

#include <cstdint>

#include "math/Vec3.h"

namespace pathtracer {

// SplitMix64 finalizer: a bijection on 64-bit integers in which every input
// bit affects about half of the output bits. Turns structured inputs
// (seed, pixel, sample) into unrelated generator states.
[[nodiscard]] constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

// PCG32 (O'Neill 2014): a 64-bit linear congruential generator whose output is
// scrambled by an xorshift and a data-dependent rotation. 16 bytes of state,
// fully specified output, and cheap enough to create one per camera sample.
class Sampler {
public:
    // Seeds exactly like the reference implementation (pcg32_srandom_r), so the
    // output can be tested against it. initseq selects one of 2^63 streams.
    explicit Sampler(std::uint64_t initstate, std::uint64_t initseq = 0) noexcept
        : state_{0}, increment_{(initseq << 1u) | 1u} {
        static_cast<void>(next_u32());
        state_ += initstate;
        static_cast<void>(next_u32());
    }

    // An independent sequence for one camera sample. Depends only on its
    // arguments, so results do not depend on the order samples are computed in.
    [[nodiscard]] static Sampler for_sample(
        std::uint32_t seed, std::uint32_t pixel_index, std::uint32_t sample_index) noexcept;

    // Uniform 32-bit value. Inline: it is called on every bounce.
    [[nodiscard]] std::uint32_t next_u32() noexcept {
        const std::uint64_t old_state = state_;
        state_ = old_state * 6364136223846793005ULL + increment_;
        const auto xorshifted =
            static_cast<std::uint32_t>(((old_state >> 18u) ^ old_state) >> 27u);
        const auto rotation = static_cast<std::uint32_t>(old_state >> 59u);
        return (xorshifted >> rotation) | (xorshifted << ((-rotation) & 31u));
    }

    // Uniform sample in [0, 1) with 32 bits of resolution; never returns 1.0.
    [[nodiscard]] double next_1d() noexcept {
        return static_cast<double>(next_u32()) * 0x1p-32;
    }

    // Returns a unit direction distributed with probability cos(theta) / pi
    // over the hemisphere around normal.
    [[nodiscard]] Vec3 sample_cosine_hemisphere(const Vec3& normal);

private:
    std::uint64_t state_;
    std::uint64_t increment_;  // always odd, required for the full 2^64 period
};

inline Sampler Sampler::for_sample(
    std::uint32_t seed, std::uint32_t pixel_index, std::uint32_t sample_index) noexcept {
    // Unique per (pixel, sample). Widen before shifting: a 32-bit << 32 is undefined.
    const std::uint64_t key = (std::uint64_t{pixel_index} << 32u) | sample_index;
    return Sampler{mix64(key ^ mix64(seed))};
}

}  // namespace pathtracer
