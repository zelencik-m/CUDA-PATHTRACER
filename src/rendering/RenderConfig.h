#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>

#include "math/Vec3.h"

namespace pathtracer {

enum class Accel { none, bvh };

// Where rendering runs. The CUDA backend exists only in builds with
// PATHTRACER_HAS_CUDA (see backend_available).
enum class Backend { cpu, cuda };

[[nodiscard]] const char* to_string(Accel accel) noexcept;
[[nodiscard]] const char* to_string(Backend backend) noexcept;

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
};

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
