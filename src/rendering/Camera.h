#pragma once

#include "geometry/Ray.h"

namespace pathtracer {

// The camera's precomputed geometry, for backends that generate rays
// themselves (the CUDA backend converts it to float). The center of pixel
// (x, y) is upper_left + x * pixel_delta_x + y * pixel_delta_y.
struct CameraFrame {
    Point3 origin;
    Point3 upper_left;
    Vec3 pixel_delta_x;
    Vec3 pixel_delta_y;
};

class Camera {
public:
    Camera(int image_width, int image_height, double vertical_fov_degrees,
           const Point3& position = Point3{0.0, 0.0, 0.0},
           const Point3& target = Point3{0.0, 0.0, -1.0},
           const Vec3& up = Vec3{0.0, 1.0, 0.0});

    [[nodiscard]] Ray ray_for_pixel(
    int x, int y,
    double offset_x = 0.0,
    double offset_y = 0.0) const;

    [[nodiscard]] CameraFrame frame() const noexcept {
        return {origin_, upper_left_corner_, pixel_delta_x_, pixel_delta_y_};
    }

private:
    Point3 origin_;
    Point3 upper_left_corner_;
    Vec3 pixel_delta_x_;
    Vec3 pixel_delta_y_;
};

}  // namespace pathtracer
