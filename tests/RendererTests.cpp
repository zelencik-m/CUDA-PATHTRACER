#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "geometry/Sphere.h"
#include "geometry/TriangleMesh.h"
#include "materials/Dielectric.h"
#include "materials/Emission.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"
#include "rendering/Renderer.h"
#include "scene/Scene.h"

namespace {
using namespace pathtracer;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_covers_exactly_once(int width, int height, int tile_size) {
    const std::vector<Tile> tiles = make_tiles(width, height, tile_size);
    std::vector<int> hits(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
    for (const Tile& tile : tiles) {
        check(tile.x0 < tile.x1 && tile.y0 < tile.y1, "tile must not be empty");
        check(tile.x0 >= 0 && tile.y0 >= 0 && tile.x1 <= width && tile.y1 <= height,
              "tile must lie inside the image");
        for (int y = tile.y0; y < tile.y1; ++y) {
            for (int x = tile.x0; x < tile.x1; ++x) {
                ++hits[static_cast<std::size_t>(y) * static_cast<std::size_t>(width)
                       + static_cast<std::size_t>(x)];
            }
        }
    }
    for (const int count : hits) {
        check(count == 1, "every pixel must be covered exactly once");
    }
}

void test_tiles_cover_every_pixel_once() {
    check_covers_exactly_once(400, 225, 16);  // benchmark size, 1-px-tall last row
    check_covers_exactly_once(17, 5, 4);      // neither side divisible
    check_covers_exactly_once(1, 1, 16);      // tile larger than the image
    check_covers_exactly_once(16, 16, 16);    // exactly one tile
    check_covers_exactly_once(7, 3, 1);       // one-pixel tiles
}

void test_tile_count_and_order() {
    const std::vector<Tile> tiles = make_tiles(400, 225, 16);
    check(tiles.size() == 25 * 15, "400x225 at 16 px must give 25 x 15 tiles");

    const Tile& last = tiles.back();
    check(last.x0 == 384 && last.y0 == 224 && last.x1 == 400 && last.y1 == 225,
          "last tile must be the clipped bottom-right corner");

    for (std::size_t i = 1; i < tiles.size(); ++i) {
        const Tile& previous = tiles[i - 1];
        const Tile& current = tiles[i];
        check(current.y0 > previous.y0 || (current.y0 == previous.y0 && current.x0 > previous.x0),
              "tiles must be in row-major order");
    }
}

void test_rejects_invalid_tile_size() {
    bool threw = false;
    try {
        static_cast<void>(make_tiles(4, 4, 0));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "tile_size 0 must throw");
}

void test_rejects_invalid_thread_count() {
    Scene scene;
    RenderConfig config;
    config.width = 4;
    config.height = 4;
    config.threads = 0;
    bool threw = false;
    try {
        static_cast<void>(render(scene, config));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "threads 0 must throw");
}

Scene test_scene() {
    Scene scene;
    const auto grey = scene.add_material(Lambertian{Color{0.5, 0.5, 0.5}});
    scene.add_hittable(Sphere{Point3{0, -100.5, -1}, 100.0, grey});
    scene.add_hittable(TriangleMesh{
        {Point3{-1, -0.5, -2}, Point3{1, -0.5, -2}, Point3{1, 1, -2}, Point3{-1, 1, -2}},
        {{0, 1, 2}, {0, 2, 3}},
        grey});
    return scene;
}

// Every material and the emitter, so every code path that draws random numbers
// (diffuse bounce, glass reflect/refract choice, light sampling) is exercised.
Scene mixed_scene() {
    Scene scene;
    const auto grey = scene.add_material(Lambertian{Color{0.5, 0.5, 0.5}});
    const auto metal = scene.add_material(Metal{Color{0.8, 0.6, 0.2}});
    const auto glass = scene.add_material(Dielectric{1.5});
    const auto light = scene.add_material(Emission{Color{4, 4, 4}});
    scene.add_hittable(Sphere{Point3{0, -100.5, -1}, 100.0, grey});
    scene.add_hittable(Sphere{Point3{-0.6, 0, -1.2}, 0.4, metal});
    scene.add_hittable(Sphere{Point3{0.6, 0, -1.2}, 0.4, glass});
    scene.add_hittable(Sphere{Point3{0, 0.1, -2}, 0.5, grey});
    scene.add_hittable(TriangleMesh{
        {Point3{-0.5, 1.2, -1.5}, Point3{0.5, 1.2, -1.5}, Point3{0.5, 1.2, -0.8},
         Point3{-0.5, 1.2, -0.8}},
        {{0, 2, 1}, {0, 3, 2}},
        light});
    return scene;
}

bool images_identical(const Image& a, const Image& b) {
    if (a.width() != b.width() || a.height() != b.height()) return false;
    for (int y = 0; y < a.height(); ++y) {
        for (int x = 0; x < a.width(); ++x) {
            const Color& p = a.pixel(x, y);
            const Color& q = b.pixel(x, y);
            if (p.x() != q.x() || p.y() != q.y() || p.z() != q.z()) return false;
        }
    }
    return true;
}

// The tile size changes only the order of pixels, never their values.
void test_image_does_not_depend_on_tile_size() {
    Scene scene = test_scene();
    scene.build_bvh();
    RenderConfig config;
    config.width = 37;
    config.height = 23;
    config.samples_per_pixel = 4;
    config.max_bounces = 3;
    config.tile_size = 16;
    const Image reference = render(scene, config);

    for (const int tile_size : {1, 7, 64}) {
        config.tile_size = tile_size;
        check(images_identical(render(scene, config), reference),
              "image must not depend on the tile size");
    }
}

bool counters_equal(const RenderCounters& a, const RenderCounters& b) {
    return a.rays == b.rays && a.traversal.aabb_tests == b.traversal.aabb_tests
           && a.traversal.primitive_tests == b.traversal.primitive_tests;
}

// Threads change only who renders a tile and when, never a pixel's value or the
// amount of work.
void test_image_does_not_depend_on_threads() {
    Scene scene = mixed_scene();
    scene.build_bvh();
    RenderConfig config;
    config.width = 37;  // odd sizes: clipped edge tiles
    config.height = 23;
    config.samples_per_pixel = 4;
    config.max_bounces = 5;
    config.threads = 1;
    config.tile_size = 16;
    RenderCounters reference_counters;
    const Image reference = render(scene, config, {}, &reference_counters);
    check(reference_counters.rays > 0, "reference render must trace rays");

    // {threads, tile_size}: (4, 1) has 851 tiles and heavy counter contention;
    // (8, 64) and (3, 100) have one tile, so only one worker runs.
    const std::pair<int, int> cases[] = {{2, 7}, {4, 1}, {8, 64}, {3, 100}, {10, 16}};
    for (const auto& [threads, tile_size] : cases) {
        config.threads = threads;
        config.tile_size = tile_size;
        RenderCounters counters;
        check(images_identical(render(scene, config, {}, &counters), reference),
              "image must not depend on threads or tile size");
        check(counters_equal(counters, reference_counters),
              "counters must not depend on threads or tile size");
    }
}

void test_progress_runs_on_calling_thread() {
    Scene scene = mixed_scene();
    scene.build_bvh();
    RenderConfig config;
    config.width = 37;
    config.height = 23;
    config.samples_per_pixel = 1;
    config.max_bounces = 2;
    config.threads = 4;
    config.tile_size = 4;
    const std::thread::id caller = std::this_thread::get_id();
    std::vector<std::pair<int, int>> calls;
    bool on_caller = true;
    static_cast<void>(render(scene, config, [&](int completed, int total) {
        on_caller = on_caller && std::this_thread::get_id() == caller;
        calls.emplace_back(completed, total);
    }));

    check(on_caller, "progress must only be reported on the calling thread");
    const int total = static_cast<int>(make_tiles(37, 23, 4).size());
    check(!calls.empty() && calls.front() == std::pair{0, total}, "progress must start at 0");
    check(calls.back() == std::pair{total, total}, "progress must end at total");
    for (std::size_t i = 1; i < calls.size(); ++i) {
        check(calls[i].first >= calls[i - 1].first, "progress must never go backwards");
        check(calls[i].second == total, "total must stay the tile count");
    }
}

}  // namespace

int main() {
    try {
        test_tiles_cover_every_pixel_once();
        test_tile_count_and_order();
        test_rejects_invalid_tile_size();
        test_image_does_not_depend_on_tile_size();
        test_rejects_invalid_thread_count();
        test_image_does_not_depend_on_threads();
        test_progress_runs_on_calling_thread();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
