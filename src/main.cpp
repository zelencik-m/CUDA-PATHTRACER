#include <exception>
#include <iostream>

#include "geometry/Sphere.h"
#include "materials/Lambertian.h"
#include "rendering/Renderer.h"

int main(int argc, char* argv[]) {
    try {
        const pathtracer::ParsedArguments arguments = pathtracer::parse_arguments(argc, argv);
        if (arguments.show_help) {
            pathtracer::print_usage(std::cout, argv[0]);
            return 0;
        }

        pathtracer::Scene scene;
        const auto red = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.8, 0.1, 0.1}});
        const auto blue = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.1, 0.2, 0.8}});

        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.8, 0.0, -1.0}, 0.5, red});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-0.8, 0.0, -1.0}, 0.5, blue});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.0, 0.0, -1.2}, 0.5, red});

        pathtracer::Image image = pathtracer::render(scene, arguments.config);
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
