#include "rendering/PathIntegrator.h"

#include <limits>
#include <stdexcept>
#include <variant>

#include "materials/Lambertian.h"
#include "rendering/HitRecord.h"
#include "rendering/Sampler.h"
#include "scene/Scene.h"

namespace pathtracer {
namespace {

constexpr double minimum_hit_distance = 0.001;

Color sky_color(const Ray& ray) {
    const Vec3 unit_direction = normalize(ray.direction());
    const double blend = 0.5 * (unit_direction.y() + 1.0);
    const Color bottom{1.0, 1.0, 1.0};
    const Color top{0.5, 0.7, 1.0};
    return (1.0 - blend) * bottom + blend * top;
}

}  // namespace

PathIntegrator::PathIntegrator(const Scene& scene, int max_bounces)
    : scene_{scene}, max_bounces_{max_bounces} {
    if (max_bounces <= 0) {
        throw std::invalid_argument("max_bounces must be positive");
    }
}

Color PathIntegrator::trace(const Ray& camera_ray, Sampler& sampler) const {
    Ray ray = camera_ray;
    Color throughput{1.0, 1.0, 1.0};

    // The final iteration only checks whether the ray produced by the last
    // allowed surface bounce reaches the environment.
    for (int bounce = 0; bounce <= max_bounces_; ++bounce) {
        const HitRecord hit = scene_.intersect(
            ray, minimum_hit_distance,
            std::numeric_limits<double>::infinity());

        if (!hit.hit) {
            return throughput * sky_color(ray);
        }
        if (bounce == max_bounces_) {
            return Color{0.0, 0.0, 0.0};
        }

        const Lambertian& material =
            std::get<Lambertian>(scene_.material(hit.material_id));
        throughput = throughput * material.albedo;

        ray = Ray{
            hit.point,
            sampler.sample_cosine_hemisphere(hit.normal),
        };
    }

    return Color{0.0, 0.0, 0.0};
}

}  // namespace pathtracer
