#include "rendering/RenderConfig.h"

#include <charconv>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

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

}  // namespace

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
        } else if (option == "--seed") {
            arguments.config.seed = parse_seed(
                require_value(index, argc, argv, option));
        } else {
            throw std::invalid_argument("unknown option '" + std::string(option) + "'");
        }
    }

    return arguments;
}

void print_usage(std::ostream& output, const char* executable_name) {
    output
        << "Usage: " << executable_name << " [options]\n"
        << "\n"
        << "Options:\n"
        << "      --scene <path>     JSON scene path\n"
        << "  -w, --width <pixels>   Image width (default: 400)\n"
        << "      --height <pixels>  Image height (default: 225)\n"
        << "  -o, --output <path>    Output PPM path (default: image.ppm)\n"
        << "      --samples-per-pixel <count>  Samples per pixel (default: 10)\n"
        << "      --max-bounces <count>  Maximum surface bounces (default: 10)\n"
        << "      --seed <value>     Random seed (default: 42)\n"
        << "  -h, --help             Show this help message\n";
}


}  // namespace pathtracer
