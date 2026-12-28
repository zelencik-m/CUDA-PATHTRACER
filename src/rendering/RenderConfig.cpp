#include "rendering/RenderConfig.h"

#include <charconv>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace pathtracer {
namespace {

int parse_positive_integer(std::string_view value, std::string_view option_name) {
    int result = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);

    if (error != std::errc{} || end != value.data() + value.size() || result <= 0) {
        throw std::invalid_argument(
            std::string(option_name) + " expects a positive integer, got '" + std::string(value) + "'");
    }

    return result;
}

std::string_view require_value(int& index, int argc, char* argv[], std::string_view option_name) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(option_name) + " expects a value");
    }
    return argv[++index];
}

// "WxH" (2D block) or "N" (linear block of N threads). A CUDA block holds at
// most 1024 threads.
void parse_gpu_block(std::string_view value, RenderConfig& config) {
    constexpr std::string_view option = "--gpu-block";
    const auto separator = value.find('x');
    int x = 0;
    int y = 1;
    if (separator == std::string_view::npos) {
        x = parse_positive_integer(value, option);
    } else {
        x = parse_positive_integer(value.substr(0, separator), option);
        y = parse_positive_integer(value.substr(separator + 1), option);
    }
    if (static_cast<long long>(x) * y > 1024) {
        throw std::invalid_argument("--gpu-block allows at most 1024 threads, got '"
                                    + std::string(value) + "'");
    }
    config.gpu_block_x = x;
    config.gpu_block_y = y;
    config.gpu_block_linear = separator == std::string_view::npos;
}

}  // namespace

std::string gpu_block_string(const RenderConfig& config) {
    return config.gpu_block_linear
        ? std::to_string(config.gpu_block_x)
        : std::to_string(config.gpu_block_x) + "x" + std::to_string(config.gpu_block_y);
}

const char* to_string(Accel accel) noexcept {
    switch (accel) {
    case Accel::none:
        return "none";
    case Accel::bvh:
        return "bvh";
    }
    return "unknown";
}

const char* to_string(GpuSchedule schedule) noexcept {
    switch (schedule) {
    case GpuSchedule::blocks:
        return "blocks";
    case GpuSchedule::persistent:
        return "persistent";
    }
    return "unknown";
}

const char* to_string(Backend backend) noexcept {
    switch (backend) {
    case Backend::cpu:
        return "cpu";
    case Backend::cuda:
        return "cuda";
    }
    return "unknown";
}

bool backend_available(Backend backend) noexcept {
    switch (backend) {
    case Backend::cpu:
        return true;
    case Backend::cuda:
#ifdef PATHTRACER_HAS_CUDA
        return true;
#else
        return false;
#endif
    }
    return false;
}

int default_thread_count() noexcept {
    const unsigned count = std::thread::hardware_concurrency();  // 0 means unknown
    return count > 0 ? static_cast<int>(count) : 1;
}

std::uint32_t parse_seed(std::string_view value) {
    std::uint32_t result{};
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), result);

    if (error != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument(
            "--seed expects an integer from 0 to 4294967295");
    }

    return result;
}

ParsedArguments parse_arguments(int argc, char* argv[]) {
    ParsedArguments arguments;
    // The CLI uses every core by default; the image does not depend on it.
    arguments.config.threads = default_thread_count();
#ifdef PATHTRACER_DEFAULT_SCENE
    arguments.scene_path = PATHTRACER_DEFAULT_SCENE;
#else
    arguments.scene_path = "scenes/default.json";
#endif

    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];

        if (option == "--help" || option == "-h") {
            arguments.show_help = true;
        } else if (option == "--scene") {
            const auto value = require_value(index, argc, argv, option);
            if (value.empty()) {
                throw std::invalid_argument("--scene expects a non-empty path");
            }
            arguments.scene_path = value;
        } else if (option == "--width" || option == "-w") {
            arguments.config.width = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--height") {
            arguments.config.height = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--output" || option == "-o") {
            const auto value = require_value(index, argc, argv, option);
            if (value.empty()) {
                throw std::invalid_argument(std::string(option) + " expects a non-empty path");
            }
            arguments.config.output_path = value;
        } else if (option == "--samples-per-pixel") {
            arguments.config.samples_per_pixel = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--max-bounces") {
            arguments.config.max_bounces = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--stats-json") {
            const auto value = require_value(index, argc, argv, option);
            if (value.empty()) {
                throw std::invalid_argument("--stats-json expects a non-empty path");
            }
            arguments.stats_json_path = value;
        } else if (option == "--quiet" || option == "-q") {
            arguments.quiet = true;
        } else if (option == "--seed") {
            arguments.config.seed = parse_seed(
                require_value(index, argc, argv, option));
        } else if (option == "--accel") {
            const auto value = require_value(index, argc, argv, option);
            if (value == "none") {
                arguments.config.accel = Accel::none;
            } else if (value == "bvh") {
                arguments.config.accel = Accel::bvh;
            } else {
                throw std::invalid_argument(
                    "--accel expects 'none' or 'bvh', got '" + std::string(value) + "'");
            }
        } else if (option == "--backend") {
            const auto value = require_value(index, argc, argv, option);
            if (value == "cpu") {
                arguments.config.backend = Backend::cpu;
            } else if (value == "cuda") {
                arguments.config.backend = Backend::cuda;
            } else {
                throw std::invalid_argument(
                    "--backend expects 'cpu' or 'cuda', got '" + std::string(value) + "'");
            }
        } else if (option == "--threads" || option == "-j") {
            arguments.config.threads = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--tile-size") {
            arguments.config.tile_size = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--gpu-batch") {
            arguments.config.gpu_samples_per_launch = parse_positive_integer(
                require_value(index, argc, argv, option), option);
        } else if (option == "--gpu-block") {
            parse_gpu_block(require_value(index, argc, argv, option), arguments.config);
        } else if (option == "--gpu-schedule") {
            const auto value = require_value(index, argc, argv, option);
            if (value == "blocks") {
                arguments.config.gpu_schedule = GpuSchedule::blocks;
            } else if (value == "persistent") {
                arguments.config.gpu_schedule = GpuSchedule::persistent;
            } else {
                throw std::invalid_argument("--gpu-schedule expects 'blocks' or 'persistent', got '"
                                            + std::string(value) + "'");
            }
        } else if (option == "--bvh-leaf-size") {
            arguments.config.bvh_max_leaf_size = static_cast<std::uint32_t>(
                parse_positive_integer(require_value(index, argc, argv, option), option));
        } else {
            throw std::invalid_argument("unknown option '" + std::string(option) + "'");
        }
    }

    return arguments;
}

void print_usage(std::ostream& output, const char* executable_name) {
    output
        << "Offline path tracer: renders a JSON scene to a PPM image.\n"
        << "\n"
        << "Usage: " << executable_name << " [options]\n"
        << "\n"
        << "Scene and output:\n"
        << "      --scene <path>              JSON scene file (default: scenes/default.json)\n"
        << "  -o, --output <path>             Output PPM image (default: image.ppm)\n"
        << "\n"
        << "Rendering:\n"
        << "  -w, --width <pixels>            Image width (default: 400)\n"
        << "      --height <pixels>           Image height (default: 225)\n"
        << "      --samples-per-pixel <n>     Samples per pixel (default: 10)\n"
        << "      --max-bounces <n>           Maximum surface bounces (default: 10)\n"
        << "      --seed <n>                  Random seed, 0-4294967295 (default: 42)\n"
        << "      --backend <cpu|cuda>        Where to render (default: cpu; cuda needs a\n"
        << "                                  build from a cuda-* preset)\n"
        << "      --accel <none|bvh>          Brute force or BVH intersection (default: bvh)\n"
        << "      --bvh-leaf-size <n>         Max primitives per BVH leaf (default: 4)\n"
        << "  -j, --threads <n>               Worker threads (default: all cores, here "
        << default_thread_count() << ")\n"
        << "      --tile-size <pixels>        Tile edge length (default: 16)\n"
        << "                                  The image does not depend on threads or tile size.\n"
        << "      --gpu-batch <n>             CUDA: samples per pixel per kernel launch\n"
        << "                                  (default: 16; the image does not depend on it)\n"
        << "      --gpu-block <WxH|N>         CUDA: thread-block shape, WxH pixels or N threads\n"
        << "                                  over pixels in row order (default: 8x16;\n"
        << "                                  at most 1024 threads; the image does not depend on it)\n"
        << "      --gpu-schedule <blocks|persistent>\n"
        << "                                  CUDA: a thread per pixel, or persistent warps that\n"
        << "                                  take 8x4 pixel tiles from a queue (default: blocks;\n"
        << "                                  the image does not depend on it)\n"
        << "\n"
        << "Benchmarking:\n"
        << "      --stats-json <path>         Write timings and counters as JSON\n"
        << "  -q, --quiet                     No progress bar or summary\n"
        << "\n"
        << "  -h, --help                      Show this help\n"
        << "\n"
        << "Example:\n"
        << "  " << executable_name
        << " --scene scenes/light.json --samples-per-pixel 64 -o light.ppm\n";
}


}  // namespace pathtracer
