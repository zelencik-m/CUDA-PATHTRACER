#pragma once

#include <filesystem>
#include <iosfwd>

namespace pathtracer {

struct RenderConfig {
    int width{400};
    int height{225};
    std::filesystem::path output_path{"image.ppm"};
};

struct ParsedArguments {
    RenderConfig config;
    bool show_help{false};
};

[[nodiscard]] ParsedArguments parse_arguments(int argc, char* argv[]);
void print_usage(std::ostream& output, const char* executable_name);

}  // namespace pathtracer
