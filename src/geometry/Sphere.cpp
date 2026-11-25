#include "geometry/Sphere.h"

#include <cmath>
#include <stdexcept>

namespace pathtracer {

    Sphere::Sphere(
        const Point3& center, double radius, MaterialId material_id)
        : center_(center), radius_(radius), material_id_(material_id) {
        if (radius <= 0.0) {
            throw std::invalid_argument("sphere radius must be positive");
        }
    }

    HitRecord Sphere::intersect(
        const Ray& ray, double t_min, double t_max) const noexcept {
        const Vec3 oc = ray.origin() - center_;
        const double a = ray.direction().length_squared();
        if (a == 0.0) {
            return {};
        }

        const double half_b = dot(oc, ray.direction());
        const double c = oc.length_squared() - radius_ * radius_;
        const double discriminant = half_b * half_b - a * c;

        if (discriminant < 0) {
            return {};
        }

        const double sqrt_discriminant = std::sqrt(discriminant);
        double root = (-half_b - sqrt_discriminant) / a;

        if (root < t_min || root >= t_max) {
            root = (-half_b + sqrt_discriminant) / a;
            if (root < t_min || root >= t_max) {
                return {};
            }
        }

        HitRecord hit_record;
        hit_record.hit = true;
        hit_record.t = root;
        hit_record.point = ray.at(root);
        hit_record.material_id = material_id_;
        const Vec3 outward_normal = (hit_record.point - center_) / radius_;
        hit_record.set_face_normal(ray, outward_normal);
        return hit_record;
    }

    MaterialId Sphere::material_id() const noexcept {
        return material_id_;
    }

    Aabb Sphere::primitive_bounds(std::size_t /*index*/) const noexcept {
        const Vec3 extent{radius_, radius_, radius_};
        Aabb bounds;
        bounds.expand(center_ - extent);
        bounds.expand(center_ + extent);
        return bounds;
    }

}
