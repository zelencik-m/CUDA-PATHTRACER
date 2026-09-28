#include <exception>
#include <filesystem>
#include <iostream>
#include <vector>

#include "geometry/ObjLoader.h"
#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleMesh.h"
#include "materials/Dielectric.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"
#include "rendering/Renderer.h"

int main(int argc, char* argv[]) {
    try {
        const pathtracer::ParsedArguments arguments = pathtracer::parse_arguments(argc, argv);
        if (arguments.show_help) {
            pathtracer::print_usage(std::cout, argv[0]);
            return 0;
        }

        pathtracer::Scene scene;
        const auto ground_material = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.55, 0.58, 0.62}});
        const auto red_diffuse = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.72, 0.16, 0.12}});
        const auto blue_diffuse = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.12, 0.28, 0.72}});
        const auto yellow_diffuse = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.85, 0.65, 0.12}});
        const auto green_diffuse = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.12, 0.62, 0.28}});
        const auto violet_diffuse = scene.add_material(
            pathtracer::Lambertian{pathtracer::Color{0.52, 0.16, 0.72}});
        const auto silver_metal = scene.add_material(
            pathtracer::Metal{pathtracer::Color{0.92, 0.92, 0.92}});
        const auto copper_metal = scene.add_material(
            pathtracer::Metal{pathtracer::Color{0.90, 0.48, 0.22}});
        const auto dark_metal = scene.add_material(
            pathtracer::Metal{pathtracer::Color{0.34, 0.42, 0.52}});
        const auto glass_material = scene.add_material(
            pathtracer::Dielectric{1.5});

        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.0, -100.5, -1.5}, 100.0, ground_material});

        // Main row: each currently supported material is clearly visible.
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-0.95, 0.0, -1.15}, 0.5, glass_material});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.15, 0.0, -1.35}, 0.5, red_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{1.25, 0.0, -1.55}, 0.5, silver_metal});

        // Smaller spheres add colorful geometry for the glass and metals to
        // reflect and refract.
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-1.65, -0.18, -2.35}, 0.32, copper_metal});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-0.45, 0.72, -2.05}, 0.28, yellow_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.55, 0.68, -2.25}, 0.30, silver_metal});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.05, -0.15, -2.65}, 0.35, blue_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{1.70, -0.20, -2.75}, 0.30, glass_material});

        // A wider second group varies both silhouette and material response.
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-1.70, 0.15, -3.50}, 0.65, green_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-2.40, -0.20, -1.20}, 0.30, violet_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-2.80, -0.25, -2.10}, 0.25, glass_material});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{2.20, -0.10, -2.10}, 0.40, dark_metal});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{2.65, -0.25, -3.00}, 0.25, violet_diffuse});

        // Foreground and deep-background accents provide the smallest radii.
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-1.80, -0.38, -0.90}, 0.12, yellow_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-0.10, -0.30, -0.65}, 0.20, blue_diffuse});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.90, -0.36, -0.75}, 0.14, silver_metal});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{-0.75, -0.32, -3.15}, 0.18, copper_metal});
        scene.add_sphere(pathtracer::Sphere{
            pathtracer::Point3{0.45, -0.24, -3.25}, 0.26, glass_material});

        // Upright foreground triangle makes its flat face and straight edges
        // easy to compare with the surrounding spheres.
        scene.add_triangle(pathtracer::Triangle{
            pathtracer::Point3{1.55, -0.45, -0.35},
            pathtracer::Point3{2.55, -0.45, -0.65},
            pathtracer::Point3{2.05, 0.90, -0.50}, yellow_diffuse});

        // A small indexed tetrahedron demonstrates shared vertices and mesh
        // traversal in the same scene as standalone triangles and spheres.
        scene.add_triangle_mesh(pathtracer::TriangleMesh{
            std::vector<pathtracer::Point3>{
                {-2.70, -0.38, -0.45}, {-1.90, -0.38, -0.45},
                {-2.30, 0.42, -0.45}, {-2.30, -0.05, 0.25}},
            std::vector<pathtracer::TriangleMesh::Face>{
                {0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}},
            yellow_diffuse});

        // The source-tree asset path is supplied by CMake, so this also works
        // when the renderer is launched from a different working directory.
        scene.add_triangle_mesh(pathtracer::load_obj(
            std::filesystem::path{PATHTRACER_ASSET_DIR} / "cube.obj",
            violet_diffuse));

        auto config = arguments.config;
        config.camera_position = pathtracer::Point3{3.2, 1.6, 2.8};
        config.camera_target = pathtracer::Point3{0.0, 0.05, -1.55};
        config.vertical_fov_degrees = 42.0;

        pathtracer::Image image = pathtracer::render(scene, config);
        image.write_ppm(config.output_path);

        std::cout << "Wrote " << config.width << 'x' << config.height
                  << " image to " << config.output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n\n";
        pathtracer::print_usage(std::cerr, argv[0]);
        return 1;
    }
}
