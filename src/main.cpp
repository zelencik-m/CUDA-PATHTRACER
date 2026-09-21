#include <exception>
#include <iostream>

#include "image/Image.h"
#include "rendering/RenderConfig.h"

namespace {

pathtracer::Image make_test_image(const pathtracer::RenderConfig& config) {
    pathtracer::Image image(config.width, config.height);

    for (int y = 0; y < config.height; ++y) {
        for (int x = 0; x < config.width; ++x) {
            const double red = config.width == 1
                ? 0.0
                : static_cast<double>(x) / (config.width - 1);
            const double green = config.height == 1
                ? 0.0
                : static_cast<double>(y) / (config.height - 1);

            image.set_pixel(x, y, pathtracer::Color{red, green, 0.25});
        }
    }

    return image;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const pathtracer::ParsedArguments arguments = pathtracer::parse_arguments(argc, argv);
        if (arguments.show_help) {
            pathtracer::print_usage(std::cout, argv[0]);
            return 0;
        }

        pathtracer::Image image = make_test_image(arguments.config);
        image.write_ppm(arguments.config.output_path);

        std::cout << "Wrote " << arguments.config.width << 'x' << arguments.config.height
                  << " image to " << arguments.config.output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n\n";
        pathtracer::print_usage(std::cerr, argv[0]);
        return 1;
    }
}
