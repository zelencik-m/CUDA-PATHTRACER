#include <exception>
#include <filesystem>
#include <iostream>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "cli/Console.h"
#include "cli/MemoryStats.h"
#include "rendering/RenderStats.h"
#include "rendering/Renderer.h"
#include "scene/SceneLoader.h"
#include "scene/Scene.h"

#ifdef PATHTRACER_HAS_CUDA
#include "cuda/CudaRenderer.h"
#endif

namespace {

using pathtracer::cli::format_count;
using pathtracer::cli::format_bytes;
using pathtracer::cli::format_duration;

// Paths below the current directory are shown relative to it; others as given.
std::string display_path(const std::filesystem::path& path) {
    std::error_code error;
    const auto relative = std::filesystem::relative(path, std::filesystem::current_path(), error);
    if (error || relative.empty() || *relative.begin() == "..") {
        return path.string();
    }
    return relative.string();
}

std::optional<pathtracer::BvhInfo> bvh_info(const pathtracer::Scene& scene) {
    if (!scene.has_bvh()) {
        return std::nullopt;
    }
    const pathtracer::Bvh& bvh = scene.bvh();
    return pathtracer::BvhInfo{
        .nodes = bvh.nodes().size(),
        .leaves = bvh.leaf_count(),
        .max_depth = bvh.max_depth(),
        .max_leaf_size = bvh.max_leaf_size(),
        .memory_bytes = bvh.nodes().size_bytes() + bvh.primitives().size_bytes(),
    };
}

std::string format_fixed(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.1f", value);
    return buffer;
}

// One "  label   value" row with aligned labels.
void print_row(const pathtracer::cli::Style& style, std::string_view label,
               const std::string& value) {
    std::string padded(label);
    padded.resize(11, ' ');
    std::cout << "  " << style.dim(padded) << value << '\n';
}

// The GPU in the same "  label   a · b · c" rows as the rest of the header.
void print_gpu_rows(const pathtracer::cli::Style& style, const pathtracer::CudaDeviceInfo& gpu) {
    const std::string dot = style.dim(" · ");
    char bandwidth[32];
    std::snprintf(bandwidth, sizeof bandwidth, "%.0f GB/s peak", gpu.peak_bandwidth_gb_s);

    print_row(style, "gpu",
              style.bold(gpu.name) + dot + "sm_" + std::to_string(gpu.compute_major)
                  + std::to_string(gpu.compute_minor) + dot + std::to_string(gpu.sm_count)
                  + " SMs" + dot + std::to_string(gpu.core_clock_mhz) + " MHz"
                  + style.dim(" (device " + std::to_string(gpu.index) + ")"));
    print_row(style, "vram",
              format_bytes(gpu.total_memory_bytes) + " (" + format_bytes(gpu.free_memory_bytes)
                  + " free)" + dot + std::to_string(gpu.memory_bus_bits) + "-bit" + dot
                  + bandwidth + dot + format_bytes(gpu.l2_cache_bytes) + " L2");
    print_row(style, "limits",
              format_bytes(gpu.shared_memory_per_block_bytes) + " shared/block" + dot
                  + std::to_string(gpu.max_threads_per_block) + " threads/block" + dot
                  + "warp " + std::to_string(gpu.warp_size));
}

void print_header(const pathtracer::cli::Style& style,
                  const pathtracer::ParsedArguments& arguments,
                  const pathtracer::RenderConfig& config, std::size_t object_count,
                  std::size_t primitive_count, const pathtracer::PhaseTimings& timings,
                  const std::optional<pathtracer::BvhInfo>& bvh,
                  const std::optional<pathtracer::CudaDeviceInfo>& gpu) {
    const std::string build = pathtracer::build_type();
    std::cout << '\n' << "  " << style.bold(style.accent("pathtracer")) << "  "
              << style.dim(build.empty() ? "no build type" : build + " build") << '\n';
    if (build != "Release" && build != "RelWithDebInfo") {
        std::cout << "  " << style.warn("⚠ unoptimized build: timings are not representative")
                  << '\n';
    }
    std::cout << '\n';

    const std::string dot = style.dim(" · ");
    print_row(style, "scene",
              display_path(arguments.scene_path) + dot + std::to_string(object_count) + " objects"
                  + dot + format_count(static_cast<double>(primitive_count)) + " primitives"
                  + dot + "loaded in " + format_duration(timings.scene_load_s));
    if (bvh) {
        print_row(style, "bvh",
                  format_count(static_cast<double>(bvh->nodes)) + " nodes" + dot
                      + format_count(static_cast<double>(bvh->leaves)) + " leaves" + dot
                      + "depth " + std::to_string(bvh->max_depth) + dot + "≤"
                      + std::to_string(bvh->max_leaf_size) + " per leaf" + dot
                      + format_bytes(bvh->memory_bytes) + dot + "built in "
                      + format_duration(timings.bvh_build_s));
    } else {
        print_row(style, "bvh", style.dim("off (brute force)"));
    }
    print_row(style, "image",
              std::to_string(config.width) + "×" + std::to_string(config.height) + dot
                  + std::to_string(config.samples_per_pixel) + " spp" + dot + "max "
                  + std::to_string(config.max_bounces) + " bounces" + dot + "seed "
                  + std::to_string(config.seed));
    const std::size_t tile_count =
        pathtracer::make_tiles(config.width, config.height, config.tile_size).size();
    print_row(style, "backend", pathtracer::to_string(config.backend));
    if (gpu) {
        print_gpu_rows(style, *gpu);
    }
    // Threads and tiles only apply to the CPU backend.
    if (config.backend == pathtracer::Backend::cpu) {
        print_row(style, "threads",
                  std::to_string(config.threads) + dot + std::to_string(config.tile_size) + "×"
                      + std::to_string(config.tile_size) + " tiles ("
                      + format_count(static_cast<double>(tile_count)) + ")");
    }
    std::cout << '\n' << std::flush;
}

void print_summary(const pathtracer::cli::Style& style, const pathtracer::RenderConfig& config,
                   const pathtracer::PhaseTimings& timings,
                   const std::optional<pathtracer::GpuTimings>& gpu,
                   const pathtracer::RenderCounters& counters,
                   const pathtracer::MemoryUsage& memory) {
    const double rays = static_cast<double>(counters.rays);
    const double mrays_per_s = timings.render_s > 0.0 ? rays / timings.render_s / 1e6 : 0.0;
    const std::string dot = style.dim(" · ");

    std::cout << "  " << style.good("✓") << ' ' << style.bold("Done") << " in "
              << style.bold(format_duration(timings.total_s)) << '\n'
              << '\n';
    print_row(style, "render",
              format_duration(timings.render_s) + dot + style.bold(format_count(rays) + " rays")
                  + dot + style.accent(pathtracer::cli::format_count(mrays_per_s * 1e6)
                                       + "rays/s"));
    if (gpu) {
        // Kernel time is GPU time (cudaEvents); the rest of render is
        // conversion, upload, download and the copy into the Image.
        const double kernel_mrays = gpu->kernel_s > 0.0 ? rays / gpu->kernel_s / 1e6 : 0.0;
        print_row(style, "kernel",
                  format_duration(gpu->kernel_s) + dot
                      + style.accent(pathtracer::cli::format_count(kernel_mrays * 1e6) + "rays/s")
                      + dot + std::to_string(gpu->launches) + " launches × "
                      + std::to_string(gpu->samples_per_launch) + " spp"
                      + style.dim(" (download " + format_duration(gpu->download_s) + ")"));
    } else {
        print_row(style, "cpu",
                  format_duration(timings.render_cpu_s) + dot
                      + std::to_string(static_cast<int>(
                          pathtracer::cpu_busy_fraction(timings, config.threads) * 100.0 + 0.5))
                      + "% busy" + style.dim(" (" + std::to_string(config.threads) + " threads)"));
        const auto per_ray = [rays](std::uint64_t count) {
            return rays > 0.0 ? static_cast<double>(count) / rays : 0.0;
        };
        print_row(style, "work",
                  format_fixed(per_ray(counters.traversal.aabb_tests)) + " box tests/ray" + dot
                      + format_fixed(per_ray(counters.traversal.primitive_tests))
                      + " primitive tests/ray");
    }
    print_row(style, "load", format_duration(timings.scene_load_s));
    if (config.accel == pathtracer::Accel::bvh) {
        print_row(style, "bvh", format_duration(timings.bvh_build_s));
    }
    // CUDA only. Conversion and upload are part of the render time above;
    // cuda init happened before it.
    if (gpu) {
        print_row(style, "gpu scene",
                  format_bytes(gpu->scene_bytes) + dot + "converted in "
                      + format_duration(gpu->convert_s) + dot + "uploaded in "
                      + format_duration(gpu->upload_s)
                      + style.dim(" (cuda init " + format_duration(gpu->init_s) + ")"));
    }
    print_row(style, "output", format_duration(timings.output_s));
    print_row(style, "memory",
              format_bytes(memory.peak_resident_bytes) + " peak" + dot
                  + format_count(static_cast<double>(memory.load_allocations))
                  + " allocations loading" + dot
                  + format_count(static_cast<double>(memory.render_allocations))
                  + " while rendering"
                  + style.dim(" (" + format_bytes(memory.render_allocated_bytes) + ")"));
    std::cout << '\n';
    print_row(style, "saved", style.bold(display_path(config.output_path)));
    std::cout << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
    const pathtracer::cli::Style err_style{stderr};

    pathtracer::ParsedArguments arguments;
    try {
        arguments = pathtracer::parse_arguments(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << err_style.bad("error: ") << error.what() << '\n'
                  << err_style.dim("Run with --help to see all options.") << '\n';
        return 2;
    }
    if (arguments.show_help) {
        pathtracer::print_usage(std::cout, argv[0]);
        return 0;
    }

    if (!pathtracer::backend_available(arguments.config.backend)) {
        std::cerr << err_style.bad("error: ") << "the "
                  << pathtracer::to_string(arguments.config.backend)
                  << " backend is not in this build (configure with a cuda-* preset on Linux)\n";
        return 2;
    }

    try {
        const pathtracer::cli::Style style{stdout};
        const pathtracer::Stopwatch total_timer;
        pathtracer::PhaseTimings timings;

        pathtracer::MemoryUsage memory;
        const auto before_load = pathtracer::cli::allocation_counts();
        const pathtracer::Stopwatch load_timer;
        pathtracer::LoadedScene loaded = pathtracer::load_scene(arguments.scene_path);
        timings.scene_load_s = load_timer.elapsed_seconds();
        const auto after_load = pathtracer::cli::allocation_counts();
        memory.load_allocations = after_load.count - before_load.count;
        memory.load_allocated_bytes = after_load.bytes - before_load.bytes;

        auto config = arguments.config;
        config.camera_position = loaded.camera.camera_position;
        config.camera_target = loaded.camera.camera_target;
        config.camera_up = loaded.camera.camera_up;
        config.vertical_fov_degrees = loaded.camera.vertical_fov_degrees;

        // Built before the render allocation snapshot.
        if (config.accel == pathtracer::Accel::bvh) {
            const pathtracer::Stopwatch bvh_timer;
            loaded.scene.build_bvh(config.bvh_max_leaf_size, config.threads);
            timings.bvh_build_s = bvh_timer.elapsed_seconds();
        }
        const std::optional<pathtracer::BvhInfo> bvh = bvh_info(loaded.scene);
        const std::size_t primitive_count = loaded.scene.primitive_count();

        // Create the CUDA context here, whether or not the header is printed:
        // otherwise --quiet runs (all benchmarks) would count it as render time.
        std::optional<pathtracer::CudaDeviceInfo> gpu_device;
        double cuda_init_s = 0.0;
#ifdef PATHTRACER_HAS_CUDA
        if (config.backend == pathtracer::Backend::cuda) {
            const pathtracer::Stopwatch init_timer;
            gpu_device = pathtracer::cuda_device_info();
            cuda_init_s = init_timer.elapsed_seconds();
        }
#endif

        if (!arguments.quiet) {
            print_header(style, arguments, config, loaded.scene.object_count(),
                         primitive_count, timings, bvh, gpu_device);
        }

        pathtracer::cli::ProgressBar progress;
        pathtracer::RenderProgressCallback progress_callback;
        if (!arguments.quiet) {
            progress_callback = [&progress](int completed_tiles, int total_tiles) {
                progress.update(completed_tiles, total_tiles);
            };
        }

        pathtracer::RenderCounters counters;
        const auto before_render = pathtracer::cli::allocation_counts();
        // getrusage totals cover the whole process, so take the difference.
        const double cpu_before_render = pathtracer::cli::process_cpu_seconds();
        // Set by the CUDA backend only.
        std::optional<pathtracer::GpuTimings> gpu_timings;
        const pathtracer::Stopwatch render_timer;
        // The CUDA backend counts rays but not traversal tests.
        pathtracer::Image image = [&] {
#ifdef PATHTRACER_HAS_CUDA
            if (config.backend == pathtracer::Backend::cuda) {
                pathtracer::CudaRenderResult result = pathtracer::render_cuda(loaded.scene, config, progress_callback);
                gpu_timings = result.timings;
                gpu_timings->init_s = cuda_init_s;
                counters.rays = result.rays;
                return std::move(result.image);
            }
#endif
            return pathtracer::render(loaded.scene, config, progress_callback, &counters);
        }();
        timings.render_s = render_timer.elapsed_seconds();
        timings.render_cpu_s = pathtracer::cli::process_cpu_seconds() - cpu_before_render;
        const auto after_render = pathtracer::cli::allocation_counts();
        memory.render_allocations = after_render.count - before_render.count;
        memory.render_allocated_bytes = after_render.bytes - before_render.bytes;

        const pathtracer::Stopwatch output_timer;
        image.write_ppm(config.output_path);
        timings.output_s = output_timer.elapsed_seconds();
        timings.total_s = total_timer.elapsed_seconds();
        memory.peak_resident_bytes = pathtracer::cli::peak_resident_bytes();

        if (!arguments.stats_json_path.empty()) {
            pathtracer::write_stats_json(
                arguments.stats_json_path,
                pathtracer::RunStats{
                    .scene_path = arguments.scene_path,
                    .config = config,
                    .object_count = loaded.scene.object_count(),
                    .primitive_count = primitive_count,
                    .bvh = bvh,
                    .timings = timings,
                    .counters = counters,
                    .memory = memory,
                    .gpu = gpu_timings,
                    .gpu_device = gpu_device,
                });
        }

        if (!arguments.quiet) {
            print_summary(style, config, timings, gpu_timings, counters, memory);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << err_style.bad("error: ") << error.what() << '\n';
        return 1;
    }
}
