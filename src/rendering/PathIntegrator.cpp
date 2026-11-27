#include "rendering/PathIntegrator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <variant>

#include "materials/Dielectric.h"
#include "materials/Emission.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"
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

double schlick_reflectance(
    double cosine, double index_of_refraction) noexcept {

    double reflectance_at_normal_incidence =
        (1.0 - index_of_refraction) / (1.0 + index_of_refraction);
    reflectance_at_normal_incidence *= reflectance_at_normal_incidence;
    return reflectance_at_normal_incidence
        + (1.0 - reflectance_at_normal_incidence)
            * std::pow(1.0 - cosine, 5.0);
}

}  // namespace

PathIntegrator::PathIntegrator(const Scene& scene, int max_bounces)
    : scene_{scene}, max_bounces_{max_bounces} {
    if (max_bounces <= 0) {
        throw std::invalid_argument("max_bounces must be positive");
    }
}

Color PathIntegrator::trace(const Ray& camera_ray, Sampler& sampler) const {
    RenderCounters unused_counters;
    return trace(camera_ray, sampler, unused_counters);
}

Color PathIntegrator::trace(
    const Ray& camera_ray, Sampler& sampler, RenderCounters& counters) const {
    Ray ray = camera_ray;
    Color throughput{1.0, 1.0, 1.0};

    // The final iteration only checks whether the ray produced by the last
    // allowed surface bounce reaches the environment or an emitter.
    for (int bounce = 0; bounce <= max_bounces_; ++bounce) {
        ++counters.rays;
        const HitRecord hit = scene_.intersect(
            ray, minimum_hit_distance,
            std::numeric_limits<double>::infinity(), counters.traversal);

        if (!hit.hit) {
            return throughput * sky_color(ray);
        }
        const Material& material = scene_.material(hit.material_id);
        if (const auto* emission = std::get_if<Emission>(&material)) {
            return throughput * emission->radiance;
        }
        if (bounce == max_bounces_) {
            return Color{0.0, 0.0, 0.0};
        }

        if (const auto* lambertian = std::get_if<Lambertian>(&material)) {
            throughput = throughput * lambertian->albedo;
            ray = Ray{
                hit.point,
                sampler.sample_cosine_hemisphere(hit.normal),
            };
        } else if (const auto* metal = std::get_if<Metal>(&material)) {
            throughput = throughput * metal->reflectance;
            ray = Ray{
                hit.point,
                reflect(ray.direction(), hit.normal),
            };
        } else if (const auto* dielectric = std::get_if<Dielectric>(&material)) {
            const Vec3 unit_direction = normalize(ray.direction());
            const double refraction_ratio = hit.front_face
                ? 1.0 / dielectric->index_of_refraction
                : dielectric->index_of_refraction;

            const double cos_theta =
                std::min(dot(-unit_direction, hit.normal), 1.0);
            const double sin_theta =
                std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
            const bool cannot_refract = refraction_ratio * sin_theta > 1.0;
            const bool should_reflect = cannot_refract
                || schlick_reflectance(
                       cos_theta, dielectric->index_of_refraction)
                    > sampler.next_1d();

            ray = Ray{
                hit.point,
                should_reflect
                    ? reflect(unit_direction, hit.normal)
                    : refract(unit_direction, hit.normal, refraction_ratio),
            };
        }
    }

    return Color{0.0, 0.0, 0.0};
}

}  // namespace pathtracer
