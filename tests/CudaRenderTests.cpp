// The CUDA backend against the CPU reference renderer.
//
// Both backends draw the same random numbers for the same (seed, pixel,
// sample), so at equal settings they trace the same paths. Images then differ
// only where float and double rounding send a path down a different branch:
// a few isolated pixels. A porting bug (a wrong formula, a missing object, a
// shifted random sequence) changes many pixels or the ray count, so the
// thresholds below can be tight.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cuda/CudaRenderer.h"
#include "rendering/RenderConfig.h"
#include "rendering/RenderStats.h"
#include "rendering/Renderer.h"
#include "scene/SceneLoader.h"

#ifndef PATHTRACER_SOURCE_DIR
#error "PATHTRACER_SOURCE_DIR must be defined by CMake"
#endif

namespace {
using namespace pathtracer;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct Loaded {
    Scene scene;
    RenderConfig config;
};

// Scene and render settings, prepared like main() does.
Loaded load(const char* relative_path, int width, int height, int spp, bool bvh = true) {
    LoadedScene loaded =
        load_scene(std::filesystem::path(PATHTRACER_SOURCE_DIR) / relative_path);
    RenderConfig config;
    config.width = width;
    config.height = height;
    config.samples_per_pixel = spp;
    config.max_bounces = 8;
    config.seed = 42;
    config.threads = default_thread_count();
    config.camera_position = loaded.camera.camera_position;
    config.camera_target = loaded.camera.camera_target;
    config.camera_up = loaded.camera.camera_up;
    config.vertical_fov_degrees = loaded.camera.vertical_fov_degrees;
    config.accel = bvh ? Accel::bvh : Accel::none;
    if (bvh) {
        loaded.scene.build_bvh(config.bvh_max_leaf_size, config.threads);
    }
    return {std::move(loaded.scene), config};
}

// Output value of one channel: the gamma and clamp Image::write_ppm applies.
double displayed(double linear) {
    return std::clamp(std::sqrt(std::max(0.0, linear)), 0.0, 1.0);
}

struct Difference {
    double rmse;             // over all channels, in displayed [0, 1] units
    double differing_share;  // pixels with some channel off by more than 2/255
};

Difference difference(const Image& a, const Image& b) {
    check(a.width() == b.width() && a.height() == b.height(), "image sizes differ");
    double squared = 0.0;
    std::size_t differing = 0;
    for (int y = 0; y < a.height(); ++y) {
        for (int x = 0; x < a.width(); ++x) {
            const Color& p = a.pixel(x, y);
            const Color& q = b.pixel(x, y);
            double largest = 0.0;
            for (std::size_t c = 0; c < 3; ++c) {
                const double d = displayed(p[c]) - displayed(q[c]);
                squared += d * d;
                largest = std::max(largest, std::abs(d));
            }
            differing += largest > 2.0 / 255.0;
        }
    }
    const double pixels = static_cast<double>(a.width()) * a.height();
    return {std::sqrt(squared / (3.0 * pixels)), static_cast<double>(differing) / pixels};
}

// GPU and CPU agree at the same settings: same ray count (within a few rays
// that ended differently) and almost all pixels within 2/255.
void check_matches_cpu(const char* path, int width, int height, int spp, bool bvh = true) {
    const Loaded loaded = load(path, width, height, spp, bvh);
    RenderCounters cpu_counters;
    const Image cpu = render(loaded.scene, loaded.config, {}, &cpu_counters);
    const CudaRenderResult gpu = render_cuda(loaded.scene, loaded.config);

    const std::string where = std::string(path) + (bvh ? "" : " (no BVH)") + ": ";
    const double ray_ratio =
        static_cast<double>(gpu.rays) / static_cast<double>(cpu_counters.rays);
    check(std::abs(ray_ratio - 1.0) < 0.002,
          where + "ray count differs: GPU " + std::to_string(gpu.rays) + ", CPU "
              + std::to_string(cpu_counters.rays));

    const Difference d = difference(gpu.image, cpu);
    check(d.differing_share < 0.01,
          where + std::to_string(d.differing_share * 100.0) + "% of pixels differ by > 2/255");
    check(d.rmse < 0.01, where + "rmse " + std::to_string(d.rmse));
}

void test_spheres_match_cpu() {
    check_matches_cpu("scenes/light.json", 160, 90, 4);
    // Radius-1000 ground sphere: float precision of large spheres.
    check_matches_cpu("scenes/bench_spheres_many.json", 160, 90, 4);
}

// Triangles and BVH traversal; every material type (default.json); a
// radius-1e5 ground sphere in a scene ~100 units across (bench_teapot).
void test_meshes_match_cpu() {
    check_matches_cpu("scenes/default.json", 160, 90, 4);
    check_matches_cpu("scenes/bench_mesh.json", 160, 90, 4);
    check_matches_cpu("scenes/bench_teapot.json", 160, 90, 4);
    check_matches_cpu("scenes/bench_bunny.json", 160, 90, 4);
}

// --accel none: brute force on both backends.
void test_brute_force_matches_cpu() {
    check_matches_cpu("scenes/default.json", 160, 90, 4, false);
    check_matches_cpu("scenes/bench_mesh.json", 80, 45, 2, false);
}

// The image and the ray count do not depend on how samples are split into
// launches: the kernel adds samples to the stored sum one at a time, so the
// float additions happen in the same order. Exact equality, not a tolerance.
void test_batch_size_does_not_change_the_image() {
    Loaded loaded = load("scenes/default.json", 96, 54, 12);
    loaded.config.gpu_samples_per_launch = 12;
    const CudaRenderResult one_launch = render_cuda(loaded.scene, loaded.config);
    for (const int per_launch : {1, 5, 64}) {
        loaded.config.gpu_samples_per_launch = per_launch;
        const CudaRenderResult batched = render_cuda(loaded.scene, loaded.config);
        const std::string where = std::to_string(per_launch) + " spp per launch: ";
        check(batched.rays == one_launch.rays, where + "ray count differs");
        check(batched.timings.launches == (12 + per_launch - 1) / per_launch,
              where + "launch count");
        for (int y = 0; y < 54; ++y) {
            for (int x = 0; x < 96; ++x) {
                const Color& a = batched.image.pixel(x, y);
                const Color& b = one_launch.image.pixel(x, y);
                check(a.x() == b.x() && a.y() == b.y() && a.z() == b.z(),
                      where + "pixel (" + std::to_string(x) + ", " + std::to_string(y)
                          + ") differs");
            }
        }
    }
}

// Each pixel is computed by one thread from its own random sequence, so the
// thread-block shape changes speed only: bit-identical image and ray count.
// 100x57 is not a multiple of any block, so edge blocks have idle threads.
void test_block_shape_does_not_change_the_image() {
    Loaded loaded = load("scenes/bench_mesh.json", 100, 57, 3);
    const CudaRenderResult reference = render_cuda(loaded.scene, loaded.config);  // 8x16
    struct Shape {
        int x, y;
        bool linear;
    };
    for (const Shape shape : {Shape{16, 16, false}, Shape{8, 8, false}, Shape{32, 4, false}, Shape{32, 8, false},
                              Shape{7, 3, false}, Shape{128, 1, true}, Shape{256, 1, true},
                              Shape{96, 1, true}}) {
        loaded.config.gpu_block_x = shape.x;
        loaded.config.gpu_block_y = shape.y;
        loaded.config.gpu_block_linear = shape.linear;
        const CudaRenderResult result = render_cuda(loaded.scene, loaded.config);
        const std::string where = "block " + gpu_block_string(loaded.config) + ": ";
        check(result.rays == reference.rays, where + "ray count differs");
        for (int y = 0; y < 57; ++y) {
            for (int x = 0; x < 100; ++x) {
                const Color& a = result.image.pixel(x, y);
                const Color& b = reference.image.pixel(x, y);
                check(a.x() == b.x() && a.y() == b.y() && a.z() == b.z(),
                      where + "pixel (" + std::to_string(x) + ", " + std::to_string(y)
                          + ") differs");
            }
        }
    }
}

// Persistent threads render the same pixels with the same samples in the
// same order, only on other threads: bit-identical image and ray count. Three
// launches check that the tile counter is reset; 100x57 leaves partial tiles
// at the right and bottom edges; 64 and 256 threads per block change how many
// warps share the queue.
void test_persistent_matches_blocks() {
    Loaded loaded = load("scenes/bench_mesh.json", 100, 57, 7);
    loaded.config.gpu_samples_per_launch = 3;
    const CudaRenderResult blocks = render_cuda(loaded.scene, loaded.config);
    loaded.config.gpu_schedule = GpuSchedule::persistent;
    for (const int threads : {64, 128, 256}) {
        loaded.config.gpu_block_x = threads;
        loaded.config.gpu_block_y = 1;
        const CudaRenderResult persistent = render_cuda(loaded.scene, loaded.config);
        const std::string where = "persistent, " + std::to_string(threads) + " threads: ";
        check(persistent.rays == blocks.rays, where + "ray count differs");
        check(persistent.timings.launches == 3, where + "launch count");
        check(difference(persistent.image, blocks.image).rmse == 0.0, where + "image differs");
        for (int y = 0; y < 57; ++y) {
            for (int x = 0; x < 100; ++x) {
                const Color& a = persistent.image.pixel(x, y);
                const Color& b = blocks.image.pixel(x, y);
                check(a.x() == b.x() && a.y() == b.y() && a.z() == b.z(),
                      where + "pixel (" + std::to_string(x) + ", " + std::to_string(y)
                          + ") differs");
            }
        }
    }
    loaded.config.gpu_block_x = 48;  // not a whole number of warps
    bool threw = false;
    try {
        static_cast<void>(render_cuda(loaded.scene, loaded.config));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "persistent with 48 threads per block should be rejected");
}

// A BVH that is a single leaf has no interior node: traversal starts at a
// leaf reference. Same image and ray count as brute force.
void test_single_leaf_bvh_matches_brute_force() {
    Scene scene;
    // Concentric spheres (glass around an emitter): their centroids coincide,
    // so the builder cannot split them and makes one leaf.
    const MaterialId glass = scene.add_material(Dielectric{1.5});
    const MaterialId light = scene.add_material(Emission{Color{4.0, 4.0, 4.0}});
    scene.add_sphere(Point3{0.0, 0.0, -1.0}, 0.5, glass);
    scene.add_sphere(Point3{0.0, 0.0, -1.0}, 0.25, light);
    RenderConfig config;
    config.width = 64;
    config.height = 36;
    config.samples_per_pixel = 4;
    config.max_bounces = 8;
    config.accel = Accel::none;
    const CudaRenderResult brute = render_cuda(scene, config);
    scene.build_bvh();
    check(scene.bvh().nodes().size() == 1, "expected a single-leaf BVH");
    config.accel = Accel::bvh;
    const CudaRenderResult bvh = render_cuda(scene, config);
    check(bvh.rays == brute.rays, "single-leaf BVH: ray count differs from brute force");
    check(difference(bvh.image, brute.image).rmse == 0.0,
          "single-leaf BVH: image differs from brute force");
}

// Progress is reported once per finished launch, ending at (launches, launches).
void test_progress_reports_every_launch() {
    Loaded loaded = load("scenes/light.json", 32, 18, 10);
    loaded.config.gpu_samples_per_launch = 3;  // 4 launches: 3 + 3 + 3 + 1
    int calls = 0;
    int last_done = -1;
    int last_total = -1;
    const CudaRenderResult result =
        render_cuda(loaded.scene, loaded.config, [&](int done, int total) {
            check(done >= last_done, "progress went backwards");
            ++calls;
            last_done = done;
            last_total = total;
        });
    check(result.timings.launches == 4, "expected 4 launches");
    check(calls == 5 && last_done == 4 && last_total == 4,
          "expected progress 0/4 .. 4/4, got " + std::to_string(calls) + " calls");
    check(result.timings.kernel_s > 0.0, "kernel time not measured");
}

}  // namespace

int main() {
    try {
        test_spheres_match_cpu();
        test_meshes_match_cpu();
        test_brute_force_matches_cpu();
        test_batch_size_does_not_change_the_image();
        test_block_shape_does_not_change_the_image();
        test_single_leaf_bvh_matches_brute_force();
        test_persistent_matches_blocks();
        test_progress_reports_every_launch();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
