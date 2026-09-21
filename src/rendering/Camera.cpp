#include "rendering/Camera.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace pathtracer {

Camera::Camera(
    int image_width,
    int image_height,
    double vertical_fov_degrees)
    : origin_{0.0, 0.0, 0.0} {
    if (image_width <= 0 || image_height <= 0) {
        throw std::invalid_argument("camera image dimensions must be positive");
    }

    if (vertical_fov_degrees <= 0.0 || vertical_fov_degrees >= 180.0) {
        throw std::invalid_argument("vertical field of view must be between 0 and 180");
    }

    const double aspect_ratio =
        static_cast<double>(image_width) / image_height;

    const double fov_radians =
        vertical_fov_degrees * std::numbers::pi / 180.0;

    // The image plane is one unit in front of the camera.
    const double focal_length = 1.0;
    const double viewport_height =
        2.0 * focal_length * std::tan(fov_radians / 2.0);
    const double viewport_width = viewport_height * aspect_ratio;

    const Vec3 viewport_x{viewport_width, 0.0, 0.0};
    const Vec3 viewport_y{0.0, -viewport_height, 0.0};

    pixel_delta_x_ = viewport_x / static_cast<double>(image_width);
    pixel_delta_y_ = viewport_y / static_cast<double>(image_height);

    const Point3 viewport_upper_left =
        origin_
        + Vec3{0.0, 0.0, -focal_length}
        - viewport_x / 2.0
        - viewport_y / 2.0;

    // Offset by half a pixel so rays pass through pixel centers.
    upper_left_corner_ =
        viewport_upper_left
        + 0.5 * (pixel_delta_x_ + pixel_delta_y_);
}

Ray Camera::ray_for_pixel(int x, int y) const {
    const Point3 pixel_center =
        upper_left_corner_
        + static_cast<double>(x) * pixel_delta_x_
        + static_cast<double>(y) * pixel_delta_y_;

    return Ray{origin_, normalize(pixel_center - origin_)};
}

}  // namespace pathtracer
