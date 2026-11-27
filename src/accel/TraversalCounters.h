#pragma once

#include <cstdint>

namespace pathtracer {

struct TraversalCounters {
    std::uint64_t aabb_tests{0};
    std::uint64_t primitive_tests{0};

    TraversalCounters& operator+=(const TraversalCounters& other) noexcept {
        aabb_tests += other.aabb_tests;
        primitive_tests += other.primitive_tests;
        return *this;
    }
};

}  // namespace pathtracer
