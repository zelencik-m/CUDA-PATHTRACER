#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>

#include "math/Vec3.h"

namespace pathtracer {

// How Scene::intersect finds the closest hit. An enum rather than a bool so it
// is named in stats output and has room for other builders (e.g. SAH).
enum class Accel { none, bvh };

[[nodiscard]] const char* to_string(Accel accel) noexcept;

struct RenderConfig {
    int width{400};
    int height{225};
    std::filesystem::path output_path{"image.ppm"};
    Point3 camera_position{0.0, 0.0, 0.0};
    Point3 camera_target{0.0, 0.0, -1.0};
    Vec3 camera_up{0.0, 1.0, 0.0};
    double vertical_fov_degrees{60.0};
    int samples_per_pixel{10};
    int max_bounces{10};
    std::uint32_t seed{42};
    Accel accel{Accel::bvh};
    std::uint32_t bvh_max_leaf_size{4};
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
