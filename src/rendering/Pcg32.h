#pragma once

// PCG32 random number generator, shared by the CPU (Sampler) and the GPU so
// both produce the same numbers for the same (seed, pixel, sample).
// Compiled by g++ and nvcc: integer code only.

#include <cstdint>

#include "common/HostDevice.h"

namespace pathtracer {

// SplitMix64 finalizer: scrambles a 64-bit value so that similar inputs give
// unrelated outputs.
[[nodiscard]] PT_HD constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

// Generator state: 16 bytes.
struct Pcg32 {
    std::uint64_t state;
    std::uint64_t increment;  // must be odd
};

// Returns the next 32-bit value and advances the state.
[[nodiscard]] PT_HD constexpr std::uint32_t pcg32_next(Pcg32& rng) noexcept {
    const std::uint64_t old_state = rng.state;
    rng.state = old_state * 6364136223846793005ULL + rng.increment;
    const auto xorshifted =
        static_cast<std::uint32_t>(((old_state >> 18u) ^ old_state) >> 27u);
    const auto rotation = static_cast<std::uint32_t>(old_state >> 59u);
    return (xorshifted >> rotation) | (xorshifted << ((-rotation) & 31u));
}

// Seeds like the reference implementation (pcg32_srandom_r).
[[nodiscard]] PT_HD constexpr Pcg32 pcg32_seed(
    std::uint64_t initstate, std::uint64_t initseq = 0) noexcept {
    Pcg32 rng{0, (initseq << 1u) | 1u};
    static_cast<void>(pcg32_next(rng));
    rng.state += initstate;
    static_cast<void>(pcg32_next(rng));
    return rng;
}

// A generator for one camera sample, depending only on its arguments.
[[nodiscard]] PT_HD constexpr Pcg32 pcg32_for_sample(
    std::uint32_t seed, std::uint32_t pixel_index, std::uint32_t sample_index) noexcept {
    // Widen before shifting: a 32-bit << 32 is undefined.
    const std::uint64_t key = (std::uint64_t{pixel_index} << 32u) | sample_index;
    return pcg32_seed(mix64(key ^ mix64(seed)));
}

}  // namespace pathtracer
