#include "rendering/RenderStats.h"

#include <boost/json.hpp>

#include <fstream>
#include <stdexcept>

// Build information is injected by CMake so every stats file records how the
// binary was compiled. An empty build type means no optimization flags.
#ifndef PATHTRACER_BUILD_TYPE
#define PATHTRACER_BUILD_TYPE "unknown"
#endif
#ifndef PATHTRACER_COMPILER
#define PATHTRACER_COMPILER "unknown"
#endif

namespace pathtracer {
namespace {

constexpr int stats_schema_version = 3;

double per_second(double count, double seconds) {
    return seconds > 0.0 ? count / seconds : 0.0;
}

double ratio(std::uint64_t numerator, std::uint64_t denominator) {
    return denominator > 0
        ? static_cast<double>(numerator) / static_cast<double>(denominator)
        : 0.0;
}

}  // namespace

const char* build_type() noexcept {
    return PATHTRACER_BUILD_TYPE;
}

double cpu_busy_fraction(const PhaseTimings& timings, int threads) noexcept {
    const double available = timings.render_s * static_cast<double>(threads);
    return available > 0.0 ? timings.render_cpu_s / available : 0.0;
}

void write_stats_json(const std::filesystem::path& path, const RunStats& stats) {
    const RenderConfig& config = stats.config;
    const auto samples = static_cast<std::uint64_t>(config.width)
                       * static_cast<std::uint64_t>(config.height)
                       * static_cast<std::uint64_t>(config.samples_per_pixel);

    boost::json::object root;
    root["schema_version"] = stats_schema_version;
    root["backend"] = to_string(config.backend);
    root["build"] = {
        {"type", PATHTRACER_BUILD_TYPE},
        {"compiler", PATHTRACER_COMPILER},
    };
    root["config"] = {
        {"scene", stats.scene_path.string()},
        {"width", config.width},
        {"height", config.height},
        {"samples_per_pixel", config.samples_per_pixel},
        {"max_bounces", config.max_bounces},
        {"seed", config.seed},
        {"accel", to_string(config.accel)},
        {"threads", config.threads},
        {"tile_size", config.tile_size},
        {"gpu_samples_per_launch", config.gpu_samples_per_launch},
        {"gpu_block", gpu_block_string(config)},
        {"gpu_schedule", to_string(config.gpu_schedule)},
        {"output", config.output_path.string()},
    };
    root["scene"] = {
        {"objects", stats.object_count},
        {"primitives", stats.primitive_count},
    };
    if (stats.bvh) {
        root["bvh"] = {
            {"nodes", stats.bvh->nodes},
            {"leaves", stats.bvh->leaves},
            {"max_depth", stats.bvh->max_depth},
            {"max_leaf_size", stats.bvh->max_leaf_size},
            {"memory_bytes", stats.bvh->memory_bytes},
        };
    } else {
        root["bvh"] = nullptr;
    }
    root["timings_s"] = {
        {"scene_load", stats.timings.scene_load_s},
        {"bvh_build", stats.timings.bvh_build_s},
        {"render", stats.timings.render_s},
        {"render_cpu", stats.timings.render_cpu_s},
        {"output", stats.timings.output_s},
        {"total", stats.timings.total_s},
    };
    root["counters"] = {
        {"rays", stats.counters.rays},
        {"samples", samples},
        {"aabb_tests", stats.counters.traversal.aabb_tests},
        {"primitive_tests", stats.counters.traversal.primitive_tests},
    };
    if (stats.gpu) {
        const GpuTimings& gpu = *stats.gpu;
        // init is not part of timings_s.render; the other phases are.
        root["gpu"] = {
            {"device", stats.gpu_device ? stats.gpu_device->name : std::string{}},
            {"init_s", gpu.init_s},
            {"convert_s", gpu.convert_s},
            {"upload_s", gpu.upload_s},
            {"kernel_s", gpu.kernel_s},
            {"download_s", gpu.download_s},
            {"scene_bytes", gpu.scene_bytes},
            {"launches", gpu.launches},
            {"samples_per_launch", gpu.samples_per_launch},
            {"kernel_registers", gpu.kernel_registers},
            {"kernel_local_bytes", gpu.kernel_local_bytes},
            {"kernel_blocks_per_sm", gpu.kernel_blocks_per_sm},
            {"kernel_warps_per_sm", gpu.kernel_warps_per_sm},
            {"kernel_grid_blocks", gpu.kernel_grid_blocks},
        };
    } else {
        root["gpu"] = nullptr;
    }
    root["memory"] = {
        {"peak_resident_bytes", stats.memory.peak_resident_bytes},
        {"load_allocations", stats.memory.load_allocations},
        {"load_allocated_bytes", stats.memory.load_allocated_bytes},
        {"render_allocations", stats.memory.render_allocations},
        {"render_allocated_bytes", stats.memory.render_allocated_bytes},
    };
    root["derived"] = {
        {"mrays_per_s",
         per_second(static_cast<double>(stats.counters.rays), stats.timings.render_s) / 1e6},
        {"msamples_per_s",
         per_second(static_cast<double>(samples), stats.timings.render_s) / 1e6},
        {"aabb_tests_per_ray",
         ratio(stats.counters.traversal.aabb_tests, stats.counters.rays)},
        {"primitive_tests_per_ray",
         ratio(stats.counters.traversal.primitive_tests, stats.counters.rays)},
        {"cpu_busy", cpu_busy_fraction(stats.timings, config.threads)},
    };

    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("could not open stats file: " + path.string());
    }
    output << boost::json::serialize(root) << '\n';
    if (!output) {
        throw std::runtime_error("failed while writing stats file: " + path.string());
    }
}

}  // namespace pathtracer
