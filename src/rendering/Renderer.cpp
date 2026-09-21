#include "rendering/Renderer.h"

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

    for (int y = 0; y < config.height; ++y) {
        for (int x = 0; x < config.width; ++x) {
            const Ray ray = camera.ray_for_pixel(x, y);
            const HitRecord hit_record = scene.intersect(ray);
            image.set_pixel(
                x,
                y,
                hit_record.hit ? normal_color(hit_record) : background_color);
        }
    }

    return image;
}

}  // namespace pathtracer
