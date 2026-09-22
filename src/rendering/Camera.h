#pragma once

#include "geometry/Ray.h"

namespace pathtracer {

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

private:
    Point3 origin_;
    Point3 upper_left_corner_;
    Vec3 pixel_delta_x_;
    Vec3 pixel_delta_y_;
};

}  // namespace pathtracer
