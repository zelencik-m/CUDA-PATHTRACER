#include <cmath>
#include <iostream>
#include <stdexcept>

#include "geometry/Sphere.h"
#include "materials/Lambertian.h"
#include "rendering/PathIntegrator.h"
#include "rendering/Sampler.h"
#include "scene/Scene.h"

namespace {
using namespace pathtracer;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool near(const Vec3& a, const Vec3& b, double tolerance = 1e-12) {
    return (a - b).length() < tolerance;
}

void test_cosine_hemisphere_samples() {
    Sampler sampler{42};

    for (const Vec3 normal : {Vec3{0, 0, 1}, Vec3{1, 0, 0}, normalize(Vec3{1, 2, 3})}) {
        double cosine_sum = 0.0;
        constexpr int sample_count = 4000;
        for (int sample = 0; sample < sample_count; ++sample) {
            const Vec3 direction = sampler.sample_cosine_hemisphere(normal);
            check(dot(direction, normal) >= 0.0, "sample left the requested hemisphere");
            check(std::abs(direction.length() - 1.0) < 1e-12, "sample is not a unit direction");
            cosine_sum += dot(direction, normal);
        }

        // A cosine-weighted hemisphere distribution has E[cos(theta)] = 2/3.
        const double mean_cosine = cosine_sum / sample_count;
        check(std::abs(mean_cosine - 2.0 / 3.0) < 0.03,
              "samples do not appear cosine weighted");
    }
}

void test_sky_gradient() {
    const Scene scene;
    const PathIntegrator integrator{scene, 1};
    Sampler sampler{42};

    check(near(integrator.trace(Ray{Point3{}, Vec3{0, 1, 0}}, sampler),
               Color{0.5, 0.7, 1.0}),
          "upward ray should see the blue end of the sky gradient");
    check(near(integrator.trace(Ray{Point3{}, Vec3{0, -1, 0}}, sampler),
               Color{1.0, 1.0, 1.0}),
          "downward ray should see the white end of the sky gradient");
}

void test_black_diffuse_surface() {
    Scene scene;
    const auto black = scene.add_material(Lambertian{Color{0, 0, 0}});
    scene.add_sphere(Sphere{Point3{0, 0, -1}, 0.5, black});

    const PathIntegrator integrator{scene, 4};
    Sampler sampler{42};
    check(near(integrator.trace(Ray{Point3{}, Vec3{0, 0, -1}}, sampler),
               Color{0, 0, 0}),
          "black diffuse surface should have zero throughput");
}

void test_rejects_invalid_bounce_limit() {
    const Scene scene;
    try {
        const PathIntegrator integrator{scene, 0};
        static_cast<void>(integrator);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected zero max_bounces to be rejected");
}

}  // namespace

int main() {
    try {
        test_cosine_hemisphere_samples();
        test_sky_gradient();
        test_black_diffuse_surface();
        test_rejects_invalid_bounce_limit();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
