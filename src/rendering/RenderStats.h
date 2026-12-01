#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

#include "accel/TraversalCounters.h"
#include "rendering/RenderConfig.h"

namespace pathtracer {

// Work counters collected while rendering. Every field is updated inside the
// render loop, so keep this small: each counter adds work to the hot path.
struct RenderCounters {
    // Rays passed to Scene::intersect: camera rays plus every bounce ray.
    std::uint64_t rays{0};
    TraversalCounters traversal;

    RenderCounters& operator+=(const RenderCounters& other) noexcept {
        rays += other.rays;
        traversal += other.traversal;
        return *this;
    }
};

// Measures elapsed wall-clock time. steady_clock is monotonic: unlike
// system_clock, it never jumps when the OS adjusts the time of day, which
// makes it the right clock for measuring intervals.
class Stopwatch {
public:
    Stopwatch() : start_{Clock::now()} {}

    [[nodiscard]] double elapsed_seconds() const {
        return std::chrono::duration<double>(Clock::now() - start_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
};

// Wall-clock time of each program phase. Setup and rendering are reported
// separately because some optimizations (for example a BVH) make setup slower
// in exchange for faster rendering.
struct PhaseTimings {
    double scene_load_s{0.0};
    double bvh_build_s{0.0};
    double render_s{0.0};
    // CPU time summed over all threads while rendering. Divided by
    // render_s * threads it gives the fraction of time the workers were busy.
    double render_cpu_s{0.0};
    double output_s{0.0};
    double total_s{0.0};
};

// Memory use of a run. Allocation counts cover operator new only (std::vector,
// std::string, make_unique, ...), which is where C++ code allocates.
struct MemoryUsage {
    std::uint64_t peak_resident_bytes{0};
    std::uint64_t load_allocations{0};
    std::uint64_t load_allocated_bytes{0};
    std::uint64_t render_allocations{0};
    std::uint64_t render_allocated_bytes{0};
};

struct BvhInfo {
    std::size_t nodes{0};
    std::size_t leaves{0};
    int max_depth{0};
    std::uint32_t max_leaf_size{0};
    std::size_t memory_bytes{0};
};

struct RunStats {
    std::filesystem::path scene_path;
    RenderConfig config;
    std::size_t object_count{0};
    std::size_t primitive_count{0};
    // Empty with --accel none.
    std::optional<BvhInfo> bvh;
    PhaseTimings timings;
    RenderCounters counters;
    MemoryUsage memory;
};

// CMake configuration this binary was built with ("Release", "Debug", ...).
// Empty means no build type, i.e. no optimization flags.
[[nodiscard]] const char* build_type() noexcept;

// Writes one machine-readable JSON object describing a run. The schema is
// consumed by tools/bench.py; bump schema_version when changing field meaning.
// render_cpu_s / (render_s * threads): ~1 means every worker ran the whole
// time; clearly lower means workers waited. 0 if unknown.
[[nodiscard]] double cpu_busy_fraction(const PhaseTimings& timings, int threads) noexcept;

void write_stats_json(const std::filesystem::path& path, const RunStats& stats);

}  // namespace pathtracer
