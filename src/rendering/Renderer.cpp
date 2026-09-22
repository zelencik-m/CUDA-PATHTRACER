#include "rendering/Renderer.h"

#include <limits>
#include <stdexcept>
#include <variant>
#include "rendering/Sampler.h"
#include "image/Color.h"
#include "rendering/Camera.h"

namespace pathtracer {

namespace {

constexpr double minimum_hit_distance = 0.001;

Color material_color(const Scene& scene, const HitRecord& hit_record) {
    return std::visit(
        [](const auto& material) -> Color {
            return material.albedo;
        },
        scene.material(hit_record.material_id));
}

}  // namespace

Image render(const Scene& scene, const RenderConfig& config) {
    Image image(config.width, config.height);
    const Camera camera(config.width, config.height, config.vertical_fov_degrees,
                        config.camera_position, config.camera_target, config.camera_up);
    const Color background_color{0.5, 0.7, 1.0};

    if (config.samples_per_pixel <= 0) {
        throw std::invalid_argument("samples_per_pixel must be positive");
    }

    Sampler sampler{config.seed};

    for (int y = 0; y < config.height; ++y) {
        for (int x = 0; x < config.width; ++x) {
            Color accumulated{0.0, 0.0, 0.0};

            for (int sample = 0; sample < config.samples_per_pixel; ++sample) {
                double offset_x = 0.0;
                double offset_y = 0.0;

                // Preserve the existing center-ray reference at one sample.
                if (config.samples_per_pixel > 1) {
                    offset_x = sampler.next_1d() - 0.5;
                    offset_y = sampler.next_1d() - 0.5;
                }

                const Ray ray =
                    camera.ray_for_pixel(x, y, offset_x, offset_y);
                const HitRecord hit_record = scene.intersect(
                    ray, minimum_hit_distance,
                    std::numeric_limits<double>::infinity());

                accumulated += hit_record.hit
                    ? material_color(scene, hit_record)
                    : background_color;
            }

            image.set_pixel(
                x, y,
                accumulated / static_cast<double>(config.samples_per_pixel));
        }
    }

    return image;
}

}  // namespace pathtracer
