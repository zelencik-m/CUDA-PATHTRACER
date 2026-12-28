#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>

#include "math/Vec3.h"

namespace pathtracer {

enum class Accel { none, bvh };

// Where rendering runs. The CUDA backend exists only in builds with
// PATHTRACER_HAS_CUDA (see backend_available).
enum class Backend { cpu, cuda };

// CUDA backend: how pixels are handed to GPU threads (experiment 018).
//   blocks:     one thread per pixel, a grid covering the image; the hardware
//               starts a new block when a whole block has finished.
//   persistent: only as many threads as fit on the GPU at once; each warp
//               takes 8x4 pixel tiles from a global counter until none remain.
enum class GpuSchedule { blocks, persistent };

[[nodiscard]] const char* to_string(Accel accel) noexcept;
[[nodiscard]] const char* to_string(Backend backend) noexcept;
[[nodiscard]] const char* to_string(GpuSchedule schedule) noexcept;

// True if this binary contains the backend's implementation.
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// Hardware threads (all cores), or 1 if the OS does not report them.
[[nodiscard]] int default_thread_count() noexcept;

struct RenderConfig {
    int width{400};
    int height{225};
    std::filesystem::path output_path{"image.ppm"};
    Backend backend{Backend::cpu};
    Point3 camera_position{0.0, 0.0, 0.0};
    Point3 camera_target{0.0, 0.0, -1.0};
    Vec3 camera_up{0.0, 1.0, 0.0};
    double vertical_fov_degrees{60.0};
    int samples_per_pixel{10};
    int max_bounces{10};
    std::uint32_t seed{42};
    Accel accel{Accel::bvh};
    std::uint32_t bvh_max_leaf_size{4};
    // Pixels per tile side; the image does not depend on it.
    int tile_size{16};
    // Worker threads; the image does not depend on it. Library callers and tests
    // stay single-threaded unless they ask; the CLI default is default_thread_count().
    int threads{1};
    // CUDA backend: samples per pixel per kernel launch. Short launches keep
    // the GPU responsive and give progress updates; the image does not depend on it.
    int gpu_samples_per_launch{16};
    // CUDA backend: thread-block shape of the megakernel; the image does not
    // depend on it. 2D blocks cover a gpu_block_x by gpu_block_y pixel
    // rectangle. With gpu_block_linear, blocks are 1D (gpu_block_x threads,
    // gpu_block_y must be 1) and threads take pixels in row-major order, so
    // a block can wrap from the end of one row to the start of the next.
    // Default 8x16 (experiment 015): each warp covers a compact 8x4 pixel
    // tile, whose rays stay more coherent than a 16x2 or 32x1 strip's, and
    // 128-thread blocks fit 9 per SM at 56 registers (75% occupancy, vs 67%
    // for 256-thread blocks). 3% faster than 16x16 on bunny-1080p.
    int gpu_block_x{8};
    int gpu_block_y{16};
    bool gpu_block_linear{false};
    // With GpuSchedule::persistent, blocks are 1D with gpu_block_x *
    // gpu_block_y threads (a multiple of 32); the image does not depend on it.
    GpuSchedule gpu_schedule{GpuSchedule::blocks};
};

// "16x16" for 2D blocks, "256" for linear (1D) blocks: the --gpu-block syntax.
[[nodiscard]] std::string gpu_block_string(const RenderConfig& config);

struct ParsedArguments {
    RenderConfig config;
    std::filesystem::path scene_path;
    // Empty means no stats file is written.
    std::filesystem::path stats_json_path;
    // Disables the progress bar so terminal output is not part of timed work.
    bool quiet{false};
    bool show_help{false};
};

[[nodiscard]] ParsedArguments parse_arguments(int argc, char* argv[]);
void print_usage(std::ostream& output, const char* executable_name);

}  // namespace pathtracer
