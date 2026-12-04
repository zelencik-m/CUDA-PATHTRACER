#pragma once

#include <cmath>

#include "geometry/Aabb.h"
#include "geometry/Ray.h"
#include "math/ForceInline.h"
#include "materials/Material.h"
#include "rendering/HitRecord.h"

namespace pathtracer {

// Plain data, so arrays of spheres can be copied to other memory (a GPU) as
// they are. Scene::add_sphere validates the radius.
struct Sphere {
    Point3 center;
    double radius{0.0};
    MaterialId material_id{invalid_material_id};
};

// Distance of the closest hit in [t_min, t_max), or no_hit. Only the
// distance: the hit record is built once per ray, for the final hit.
[[nodiscard]] PATHTRACER_FORCE_INLINE double intersect_sphere(
    const Sphere& sphere, const Ray& ray, double t_min, double t_max) noexcept {
    const Vec3 oc = ray.origin() - sphere.center;
    const double a = ray.direction().length_squared();
    if (a == 0.0) {
        return no_hit;
    }

    const double half_b = dot(oc, ray.direction());
    const double c = oc.length_squared() - sphere.radius * sphere.radius;
    const double discriminant = half_b * half_b - a * c;

    if (discriminant < 0) {
        return no_hit;
    }

    const double sqrt_discriminant = std::sqrt(discriminant);
    double root = (-half_b - sqrt_discriminant) / a;

    if (root < t_min || root >= t_max) {
        root = (-half_b + sqrt_discriminant) / a;
        if (root < t_min || root >= t_max) {
            return no_hit;
        }
    }
    return root;
}

// The hit record for a hit at distance t found by intersect_sphere.
[[nodiscard]] inline HitRecord sphere_hit_record(
    const Sphere& sphere, const Ray& ray, double t) noexcept {
    HitRecord hit_record;
    hit_record.hit = true;
    hit_record.t = t;
    hit_record.point = ray.at(t);
    hit_record.material_id = sphere.material_id;
    const Vec3 outward_normal = (hit_record.point - sphere.center) / sphere.radius;
    hit_record.set_face_normal(ray, outward_normal);
    return hit_record;
}

[[nodiscard]] inline Aabb sphere_bounds(const Sphere& sphere) noexcept {
    const Vec3 extent{sphere.radius, sphere.radius, sphere.radius};
    Aabb bounds;
    bounds.expand(sphere.center - extent);
    bounds.expand(sphere.center + extent);
    return bounds;
}

}  // namespace pathtracer
