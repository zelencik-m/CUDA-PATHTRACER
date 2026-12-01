#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "geometry/Sphere.h"
#include "geometry/TriangleMesh.h"
#include "materials/Lambertian.h"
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

}  // namespace

int main() {
    try {
        test_tiles_cover_every_pixel_once();
        test_tile_count_and_order();
        test_rejects_invalid_tile_size();
        test_image_does_not_depend_on_tile_size();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
