#include <exception>
#include <iostream>

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "geometry/Ray.h"
#include "rendering/Camera.h"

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


pathtracer::Color visualize_direction(const pathtracer::Ray& ray) {
    const pathtracer::Vec3 direction = normalize(ray.direction());

    // Convert each component from [-1, 1] into [0, 1].
    return 0.5 * pathtracer::Color{
        direction.x() + 1.0,
        direction.y() + 1.0,
        direction.z() + 1.0
    };
}

pathtracer::Image render_ray_directions(
    const pathtracer::RenderConfig& config) {
    pathtracer::Image image(config.width, config.height);
    pathtracer::Camera camera(config.width, config.height, 60.0);

    for (int y = 0; y < config.height; ++y) {
        for (int x = 0; x < config.width; ++x) {
            const pathtracer::Ray ray = camera.ray_for_pixel(x, y);
            image.set_pixel(x, y, visualize_direction(ray));
        }
    }

    return image;
}

int main(int argc, char* argv[]) {
    try {
        const pathtracer::ParsedArguments arguments = pathtracer::parse_arguments(argc, argv);
        if (arguments.show_help) {
            pathtracer::print_usage(std::cout, argv[0]);
            return 0;
        }

        pathtracer::Image image = render_ray_directions(arguments.config);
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
