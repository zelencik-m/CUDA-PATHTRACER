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

ParsedArguments parse_arguments(int argc, char* argv[]) {
    ParsedArguments arguments;

    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];

        if (option == "--help" || option == "-h") {
            arguments.show_help = true;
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
        << "  -w, --width <pixels>   Image width (default: 400)\n"
        << "      --height <pixels>  Image height (default: 225)\n"
        << "  -o, --output <path>    Output PPM path (default: image.ppm)\n"
        << "  -h, --help             Show this help message\n";
}

}  // namespace pathtracer
