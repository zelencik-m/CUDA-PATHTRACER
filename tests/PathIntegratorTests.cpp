#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include "geometry/Sphere.h"
#include "materials/Dielectric.h"
#include "materials/Emission.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"
#include "geometry/TriangleMesh.h"
#include "rendering/Camera.h"
#include "rendering/PathIntegrator.h"
#include "rendering/Renderer.h"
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
    scene.add_hittable(Sphere{Point3{0, 0, -1}, 0.5, black});

    const PathIntegrator integrator{scene, 4};
    Sampler sampler{42};
    check(near(integrator.trace(Ray{Point3{}, Vec3{0, 0, -1}}, sampler),
               Color{0, 0, 0}),
          "black diffuse surface should have zero throughput");
}

void test_metal_reflects_tinted_sky() {
    Scene scene;
    const Color reflectance{0.8, 0.6, 0.2};
    const auto metal = scene.add_material(Metal{reflectance});
    scene.add_hittable(Sphere{Point3{0, 0, -1}, 0.5, metal});

    const PathIntegrator integrator{scene, 1};
    Sampler sampler{42};
    const Color result = integrator.trace(
        Ray{Point3{}, Vec3{0, 0, -1}}, sampler);
    const Color expected = reflectance * Color{0.75, 0.85, 1.0};

    check(near(result, expected),
          "metal should reflect the sky with its reflectance tint");
}

void test_glass_transmits_at_normal_incidence() {
    Scene scene;
    const auto glass = scene.add_material(Dielectric{1.5});
    scene.add_hittable(Sphere{Point3{0, 0, -1}, 0.5, glass});

    const PathIntegrator integrator{scene, 2};
    Sampler sampler{42};
    const Color result = integrator.trace(
        Ray{Point3{}, Vec3{0, 0, -1}}, sampler);

    check(near(result, Color{0.75, 0.85, 1.0}),
          "glass should transmit through both sphere surfaces");
}

void test_glass_total_internal_reflection() {
    Scene scene;
    const auto glass = scene.add_material(Dielectric{1.5});
    scene.add_hittable(Sphere{Point3{}, 1.0, glass});

    const PathIntegrator integrator{scene, 4};
    Sampler sampler{42};
    const Color result = integrator.trace(
        Ray{Point3{0, 0, 0.9}, Vec3{1, 0, 0}}, sampler);

    check(near(result, Color{0, 0, 0}),
          "a ray above the critical angle should remain inside the sphere");
}

void test_emission_direct_and_back_face() {
    for (const Color radiance : {Color{6, 4, 2}, Color{0, 0, 0}}) {
        Scene scene;
        const auto light = scene.add_material(Emission{radiance});
        scene.add_hittable(Sphere{Point3{0, 0, -2}, 0.5, light});
        const PathIntegrator integrator{scene, 1};
        Sampler sampler{42};
        check(near(integrator.trace(Ray{Point3{}, Vec3{0, 0, -1}}, sampler), radiance),
              "direct emission should return unclamped radiance without sky contribution");
        check(near(integrator.trace(Ray{Point3{0, 0, -2}, Vec3{0, 0, 1}}, sampler), radiance),
              "emission should also be visible from inside a light");
    }
}

void test_scattered_emission_at_bounce_limit() {
    const Color tint{0.8, 0.4, 0.2};
    const Color radiance{6, 4, 2};
    for (const Material surface : {Material{Metal{tint}}, Material{Lambertian{tint}}}) {
        Scene scene;
        const auto scattering = scene.add_material(surface);
        const auto light = scene.add_material(Emission{radiance});
        scene.add_hittable(Sphere{Point3{0, 0, -1}, 0.5, scattering});
        // Every scattered ray reaches the enclosing emitter's back face.
        scene.add_hittable(Sphere{Point3{}, 10.0, light});
        const PathIntegrator integrator{scene, 1};
        Sampler sampler{42};
        check(near(integrator.trace(Ray{Point3{}, Vec3{0, 0, -1}}, sampler), tint * radiance),
              "final bounce must include emission weighted by scattering throughput");
    }
}

void test_counts_traced_rays() {
    {
        const Scene scene;
        const PathIntegrator integrator{scene, 4};
        Sampler sampler{42};
        RenderCounters counters;
        static_cast<void>(integrator.trace(Ray{Point3{}, Vec3{0, 1, 0}}, sampler, counters));
        check(counters.rays == 1, "a ray that misses everything is one traced ray");
    }
    {
        // A mirror facing the camera: camera ray, then the reflected ray escapes.
        Scene scene;
        const auto metal = scene.add_material(Metal{Color{1, 1, 1}});
        scene.add_hittable(Sphere{Point3{0, 0, -1}, 0.5, metal});
        const PathIntegrator integrator{scene, 4};
        Sampler sampler{42};
        RenderCounters counters;
        static_cast<void>(integrator.trace(Ray{Point3{}, Vec3{0, 0, -1}}, sampler, counters));
        check(counters.rays == 2, "one mirror bounce should trace two rays");
        static_cast<void>(integrator.trace(Ray{Point3{}, Vec3{0, 0, -1}}, sampler, counters));
        check(counters.rays == 4, "counters should accumulate across samples");
    }
    {
        // Total internal reflection never escapes: every allowed ray is traced.
        Scene scene;
        const auto glass = scene.add_material(Dielectric{1.5});
        scene.add_hittable(Sphere{Point3{}, 1.0, glass});
        const PathIntegrator integrator{scene, 4};
        Sampler sampler{42};
        RenderCounters counters;
        static_cast<void>(integrator.trace(Ray{Point3{0, 0, 0.9}, Vec3{1, 0, 0}}, sampler, counters));
        check(counters.rays == 5, "max_bounces + 1 rays are traced when the path never ends");
    }
}

// Ground sphere and a two-face mesh: two objects, three primitives.
Scene counting_scene() {
    Scene scene;
    const auto grey = scene.add_material(Lambertian{Color{0.5, 0.5, 0.5}});
    scene.add_hittable(Sphere{Point3{0, -100.5, -1}, 100.0, grey});
    scene.add_hittable(TriangleMesh{
        {Point3{-1, -0.5, -2}, Point3{1, -0.5, -2}, Point3{1, 1, -2}, Point3{-1, 1, -2}},
        {{0, 1, 2}, {0, 2, 3}},
        grey});
    return scene;
}

void test_counts_traversal_work() {
    const Ray toward_mesh{Point3{}, Vec3{0, 0, -1}};
    {
        const Scene scene = counting_scene();
        const PathIntegrator integrator{scene, 1};
        Sampler sampler{42};
        RenderCounters counters;
        static_cast<void>(integrator.trace(toward_mesh, sampler, counters));
        check(counters.traversal.aabb_tests == 0, "brute force tests no boxes");
        check(counters.traversal.primitive_tests == 3 * counters.rays,
              "brute force tests every primitive for every ray");
    }
    {
        Scene scene = counting_scene();
        scene.build_bvh(1);
        const PathIntegrator integrator{scene, 1};
        Sampler sampler{42};
        RenderCounters counters;
        // The camera origin is inside the ground sphere's box.
        static_cast<void>(integrator.trace(Ray{Point3{0, 5, 0}, Vec3{0, 1, 0}}, sampler, counters));
        check(counters.rays == 1, "a ray into the sky is one traced ray");
        check(counters.traversal.aabb_tests == 1 && counters.traversal.primitive_tests == 0,
              "a ray that misses the root box costs one box test");

        static_cast<void>(integrator.trace(toward_mesh, sampler, counters));
        check(counters.traversal.aabb_tests > 1, "a hit must descend below the root");
        check(counters.traversal.primitive_tests >= 1, "a hit must test a primitive");
        check(counters.traversal.primitive_tests < 3 * counters.rays,
              "the BVH must skip some primitives");
    }
}

void test_render_reports_traversal_work() {
    Scene scene = counting_scene();
    scene.build_bvh();
    RenderConfig config;
    config.width = 4;
    config.height = 4;
    config.samples_per_pixel = 2;
    config.max_bounces = 2;
    RenderCounters counters;
    static_cast<void>(render(scene, config, {}, &counters));
    check(counters.rays >= 32, "every sample traces at least the camera ray");
    check(counters.traversal.aabb_tests >= counters.rays,
          "every ray tests at least the root box");
    check(counters.traversal.primitive_tests > 0, "render must report primitive tests");
}

// A pixel's value depends only on its own (pixel, sample) sequences, not on the
// pixels rendered before it: tracing one pixel alone reproduces it exactly.
void test_pixel_does_not_depend_on_render_order() {
    Scene scene = counting_scene();
    scene.build_bvh();
    RenderConfig config;
    config.width = 3;
    config.height = 3;
    config.samples_per_pixel = 4;
    config.max_bounces = 3;
    const Image image = render(scene, config);

    const Camera camera(config.width, config.height, config.vertical_fov_degrees,
                        config.camera_position, config.camera_target, config.camera_up);
    const PathIntegrator integrator{scene, config.max_bounces};
    const int x = 2;
    const int y = 1;
    Color accumulated{0.0, 0.0, 0.0};
    for (int sample = 0; sample < config.samples_per_pixel; ++sample) {
        Sampler sampler = Sampler::for_sample(
            config.seed, static_cast<std::uint32_t>(y * config.width + x),
            static_cast<std::uint32_t>(sample));
        const double offset_x = sampler.next_1d() - 0.5;
        const double offset_y = sampler.next_1d() - 0.5;
        accumulated += integrator.trace(
            camera.ray_for_pixel(x, y, offset_x, offset_y), sampler);
    }
    const Color alone = accumulated / static_cast<double>(config.samples_per_pixel);
    const Color& rendered = image.pixel(x, y);
    check(alone.x() == rendered.x() && alone.y() == rendered.y() && alone.z() == rendered.z(),
          "a pixel traced alone must equal the same pixel in the full render");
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
        test_metal_reflects_tinted_sky();
        test_glass_transmits_at_normal_incidence();
        test_glass_total_internal_reflection();
        test_emission_direct_and_back_face();
        test_scattered_emission_at_bounce_limit();
        test_counts_traced_rays();
        test_counts_traversal_work();
        test_render_reports_traversal_work();
        test_pixel_does_not_depend_on_render_order();
        test_rejects_invalid_bounce_limit();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
