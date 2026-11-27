#include "rendering/Renderer.h"

#include <stdexcept>

#include "rendering/Camera.h"
#include "rendering/PathIntegrator.h"
#include "rendering/Sampler.h"

namespace pathtracer {

Image render(const Scene& scene, const RenderConfig& config,
             const RenderProgressCallback& progress_callback,
             RenderCounters* counters) {
    Image image(config.width, config.height);
    const Camera camera(config.width, config.height, config.vertical_fov_degrees,
                        config.camera_position, config.camera_target, config.camera_up);
    if (config.samples_per_pixel <= 0) {
        throw std::invalid_argument("samples_per_pixel must be positive");
    }

    Sampler sampler{config.seed};
    const PathIntegrator integrator{scene, config.max_bounces};
    RenderCounters local_counters;

    if (progress_callback) {
        progress_callback(0, config.height);
    }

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

                const Ray camera_ray =
                    camera.ray_for_pixel(x, y, offset_x, offset_y);
                accumulated += integrator.trace(camera_ray, sampler, local_counters);
            }

            image.set_pixel(
                x, y,
                accumulated / static_cast<double>(config.samples_per_pixel));
        }

        if (progress_callback) {
            progress_callback(y + 1, config.height);
        }
    }

    if (counters) {
        counters->rays += local_counters.rays;
        counters->traversal += local_counters.traversal;
    }
    return image;
}

}  // namespace pathtracer
