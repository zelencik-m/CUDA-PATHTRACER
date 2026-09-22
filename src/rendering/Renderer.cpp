#include "rendering/Renderer.h"

#include <stdexcept>
#include "rendering/Sampler.h"
#include "image/Color.h"
#include "rendering/Camera.h"

namespace pathtracer {

namespace {

Color normal_color(const HitRecord& hit_record) {
    return 0.5 * Color{
        hit_record.normal.x() + 1.0,
        hit_record.normal.y() + 1.0,
        hit_record.normal.z() + 1.0
    };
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
                const HitRecord hit_record = scene.intersect(ray);

                accumulated += hit_record.hit
                    ? normal_color(hit_record)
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
