#pragma once

#include "geometry/Ray.h"
#include "materials/Material.h"

namespace pathtracer {

    struct HitRecord {
        Point3 point;
        Vec3 normal;
        double t{0.0};
        MaterialId material_id{invalid_material_id};
        bool front_face{false};
        bool hit{false};

        void set_face_normal(const Ray& ray, const Vec3& outward_normal) noexcept {
            front_face = dot(ray.direction(), outward_normal) < 0;
            normal = front_face ? outward_normal : -outward_normal;
        }
    };

}
