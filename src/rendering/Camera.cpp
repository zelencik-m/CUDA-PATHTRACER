#include "rendering/Camera.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace pathtracer {

Camera::Camera(
    int image_width,
    int image_height,
    double vertical_fov_degrees,
    const Point3& position,
    const Point3& target,
    const Vec3& up)
    : origin_{position} {
    if (image_width <= 0 || image_height <= 0) {
        throw std::invalid_argument("camera image dimensions must be positive");
    }

    if (!std::isfinite(vertical_fov_degrees)
        || vertical_fov_degrees <= 0.0 || vertical_fov_degrees >= 180.0) {
        throw std::invalid_argument("vertical field of view must be between 0 and 180");
    }

    const auto finite = [](const Vec3& vector) {
        return std::isfinite(vector.x()) && std::isfinite(vector.y())
            && std::isfinite(vector.z());
    };
    const Vec3 view = target - position;
    const double view_length = view.length();
    const double up_length = up.length();
    if (!finite(position) || !finite(target) || !finite(up)
        || !std::isfinite(view_length) || view_length == 0.0
        || !std::isfinite(up_length) || up_length == 0.0) {
        throw std::invalid_argument("camera requires distinct finite position and target, and a nonzero finite up vector");
    }

    // Build a local frame: forward toward the target, right, then corrected up.
    const Vec3 forward = view / view_length;
    const Vec3 right_candidate = cross(forward, up / up_length);
    if (right_candidate.length() < 1e-12) {
        throw std::invalid_argument("camera up vector must not be parallel to its viewing direction");
    }
    const Vec3 right = normalize(right_candidate);
    const Vec3 camera_up = cross(right, forward);

    const double aspect_ratio =
        static_cast<double>(image_width) / image_height;

    const double fov_radians =
        vertical_fov_degrees * std::numbers::pi / 180.0;

    // The image plane is one unit in front of the camera.
    const double focal_length = 1.0;
    const double viewport_height =
        2.0 * focal_length * std::tan(fov_radians / 2.0);
    const double viewport_width = viewport_height * aspect_ratio;

    const Vec3 viewport_x = viewport_width * right;
    const Vec3 viewport_y = -viewport_height * camera_up;

    pixel_delta_x_ = viewport_x / static_cast<double>(image_width);
    pixel_delta_y_ = viewport_y / static_cast<double>(image_height);

    const Point3 viewport_upper_left =
        origin_
        + focal_length * forward
        - viewport_x / 2.0
        - viewport_y / 2.0;

    // Offset by half a pixel so rays pass through pixel centers.
    upper_left_corner_ =
        viewport_upper_left
        + 0.5 * (pixel_delta_x_ + pixel_delta_y_);
}

Ray Camera::ray_for_pixel(
    int x, int y,
    double offset_x, double offset_y) const {

    const Point3 sample_position =
        upper_left_corner_
        + (static_cast<double>(x) + offset_x) * pixel_delta_x_
        + (static_cast<double>(y) + offset_y) * pixel_delta_y_;

    return Ray{origin_, normalize(sample_position - origin_)};
}

}  // namespace pathtracer
