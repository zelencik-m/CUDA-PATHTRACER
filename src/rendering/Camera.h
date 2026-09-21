#pragma once

#include "geometry/Ray.h"

namespace pathtracer {

class Camera {
public:
    Camera(int image_width, int image_height, double vertical_fov_degrees);

    [[nodiscard]] Ray ray_for_pixel(int x, int y) const;

private:
    Point3 origin_;
    Point3 upper_left_corner_;
    Vec3 pixel_delta_x_;
    Vec3 pixel_delta_y_;
};

}  // namespace pathtracer
