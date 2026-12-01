#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "geometry/Sphere.h"
#include "rendering/Camera.h"
#include "rendering/Renderer.h"

namespace {
using namespace pathtracer;

// Unlike assert(), these checks also run in Release builds.
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool near(const Vec3& a, const Vec3& b) {
    return (a - b).length() < 1e-12;
}

template <typename Function>
void rejects(Function function) {
    try { function(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid camera to be rejected");
}

void test_camera() {
    const Camera original(3, 3, 90.0);
    check(near(original.ray_for_pixel(1, 1).direction(), Vec3{0, 0, -1}), "default center direction");
    check(near(original.ray_for_pixel(0, 0).direction(), normalize(Vec3{-2.0 / 3, 2.0 / 3, -1})), "pixel centers and orientation");

    const Point3 position{2, 3, 4};
    const Camera translated(3, 3, 90.0, position, Point3{2, 3, 3});
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            const Ray ray = translated.ray_for_pixel(x, y);
            check(near(ray.origin(), position), "translated ray origin");
            check(near(ray.direction(), original.ray_for_pixel(x, y).direction()), "translation preserves directions");
            check(std::abs(ray.direction().length() - 1) < 1e-12, "unit ray direction");
        }
    }

    const Camera rotated(3, 3, 90.0, position, Point3{3, 3, 4});
    check(near(rotated.ray_for_pixel(1, 1).direction(), Vec3{1, 0, 0}), "rotated center direction");
    check(rotated.ray_for_pixel(2, 1).direction().z() > 0, "rotated right axis");
    const Camera rolled(3, 3, 90.0, Point3{}, Point3{0, 0, -1}, Vec3{1, 0, 0});
    check(rolled.ray_for_pixel(1, 0).direction().x() > 0, "custom up controls roll");
    const Camera tilted_up(3, 3, 90.0, Point3{}, Point3{0, 0, -1}, Vec3{0, 2, 1});
    check(near(tilted_up.ray_for_pixel(0, 0).direction(), original.ray_for_pixel(0, 0).direction()), "up is orthogonalized");

    const Camera wide(6, 3, 90.0);
    check(near(wide.ray_for_pixel(0, 1).direction(), normalize(Vec3{-5.0 / 3, 0, -1})), "aspect ratio");
    const Camera narrow(3, 3, 60.0);
    check(std::abs(narrow.ray_for_pixel(0, 1).direction().x()) < std::abs(original.ray_for_pixel(0, 1).direction().x()), "smaller field of view");
    check(near(Camera(1, 1, 60).ray_for_pixel(0, 0).direction(), Vec3{0, 0, -1}), "single pixel image");

    rejects([] { Camera camera(0, 3, 60); });
    rejects([] { Camera camera(3, -1, 60); });
    for (double fov : {0.0, 180.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        rejects([fov] { Camera camera(3, 3, fov); });
    }
    rejects([] { Camera camera(3, 3, 60, Point3{}, Point3{}); });
    rejects([] { Camera camera(3, 3, 60, Point3{}, Point3{0, 0, -1}, Vec3{}); });
    for (double sign : {-1.0, 1.0}) {
        rejects([sign] { Camera camera(3, 3, 60, Point3{}, Point3{0, 0, -1}, Vec3{0, 0, sign}); });
    }
    rejects([] { Camera camera(3, 3, 60, Point3{std::numeric_limits<double>::infinity(), 0, 0}); });
}

void test_render_viewpoints() {
    Scene scene;
    // A black surface stays black under path tracing. If one of these camera
    // rays misses the sphere, it returns the non-black sky instead.
    const Color albedo{0.0, 0.0, 0.0};
    const auto material = scene.add_material(Lambertian{albedo});
    scene.add_hittable(Sphere{Point3{0, 0, -3}, 1, material});
    scene.add_hittable(Sphere{Point3{0, 0, -6}, 1, material});
    RenderConfig config;
    config.width = config.height = 1;
    config.samples_per_pixel = 1;
    int first_completed = -1;
    int last_completed = -1;
    const Image default_view = render(
        scene, config,
        [&first_completed, &last_completed](int completed_tiles, int total_tiles) {
            check(total_tiles == 1, "progress reports total tiles");
            check(completed_tiles >= last_completed, "progress never goes backwards");
            if (first_completed < 0) first_completed = completed_tiles;
            last_completed = completed_tiles;
        });
    check(first_completed == 0 && last_completed == 1,
          "progress reports the initial and completed states");
    check(near(default_view.pixel(0, 0), albedo), "default view hits sphere");
    config.camera_position = Point3{3, 0, -3};
    config.camera_target = Point3{0, 0, -3};
    check(near(render(scene, config).pixel(0, 0), albedo), "side view hits sphere");
    config.camera_position = Point3{0, 3, -3};
    config.camera_up = Vec3{0, 0, -1};
    check(near(render(scene, config).pixel(0, 0), albedo), "top view hits sphere");
}
}  // namespace

int main() {
    try {
        test_camera();
        test_render_viewpoints();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
