#pragma once

#include <cstdint>

namespace pathtracer::cli {

// Heap allocations made through operator new since the program started.
// Counting works by replacing the global operator new/delete in MemoryStats.cpp,
// which is linked only into the pathtracer executable (not the core library or
// the tests). The cost is one relaxed atomic add per allocation.
struct AllocationCounts {
    std::uint64_t count{0};
    std::uint64_t bytes{0};
};

[[nodiscard]] AllocationCounts allocation_counts() noexcept;

// Peak resident set size: the most physical memory this process has held at
// once, in bytes, as reported by the OS (getrusage). 0 if unavailable.
[[nodiscard]] std::uint64_t peak_resident_bytes() noexcept;

// CPU time this process has used so far, summed over all threads (user +
// system), in seconds, as reported by the OS (getrusage). 0 if unavailable.
// Take the difference of two calls to measure one phase.
[[nodiscard]] double process_cpu_seconds() noexcept;

}  // namespace pathtracer::cli
