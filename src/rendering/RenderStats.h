#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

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

// Properties of the GPU the CUDA backend uses (filled by cuda_device_info in
// CUDA builds). Plain data, so main.cpp can print it without CUDA headers.
struct CudaDeviceInfo {
    int index{0};
    std::string name;
    int compute_major{0};  // compute capability, e.g. 8.6 for sm_86
    int compute_minor{0};
    int sm_count{0};
    std::size_t total_memory_bytes{0};
    std::size_t free_memory_bytes{0};
    int core_clock_mhz{0};
    int memory_clock_mhz{0};
    int memory_bus_bits{0};
    // Theoretical DRAM bandwidth: 2 transfers per clock (DDR) * bus width.
    double peak_bandwidth_gb_s{0.0};
    std::size_t l2_cache_bytes{0};
    std::size_t shared_memory_per_block_bytes{0};
    int max_threads_per_block{0};
    int warp_size{0};
};

// CUDA backend phases. Plain data, so main.cpp can print it without CUDA headers.
struct GpuTimings {
    // CUDA context creation, by the first CUDA call of the process. Measured by
    // main() before the render timer starts: NOT part of render_s, because it
    // is a one-time cost that would otherwise hide the kernel time.
    double init_s{0.0};
    // The phases below happen inside render_cuda and are part of render_s.
    double convert_s{0.0};  // Scene -> GPU structs, on the CPU
    // cudaMalloc + host -> device copies (cudaMemcpy is synchronous), so not
    // pure transfer time.
    double upload_s{0.0};
    // All kernel launches, from the first launch to the end of the last,
    // measured with cudaEvents on the GPU's own clock.
    double kernel_s{0.0};
    // Accumulation buffer device -> host, after the last kernel finished.
    double download_s{0.0};
    std::size_t scene_bytes{0};
    int launches{0};
    int samples_per_launch{0};
    // Megakernel resources, from the CUDA runtime: they depend on the build
    // (PATHTRACER_CUDA_MAXRREGCOUNT) and the block shape, not on the scene.
    int kernel_registers{0};          // per thread
    std::size_t kernel_local_bytes{0};  // per thread: stack frame + spills
    int kernel_blocks_per_sm{0};      // resident blocks per SM at this block shape
    int kernel_warps_per_sm{0};       // = theoretical occupancy x 48 on sm_86
    int kernel_grid_blocks{0};        // blocks per launch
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
    // CUDA backend only.
    std::optional<GpuTimings> gpu;
    std::optional<CudaDeviceInfo> gpu_device;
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
