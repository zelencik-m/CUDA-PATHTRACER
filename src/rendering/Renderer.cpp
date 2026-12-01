#include "rendering/Renderer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "rendering/Camera.h"
#include "rendering/PathIntegrator.h"
#include "rendering/Sampler.h"

namespace pathtracer {

namespace {

void render_tile(const Tile& tile, const Camera& camera, const PathIntegrator& integrator,
                 const RenderConfig& config, Image& image, RenderCounters& counters) {
    for (int y = tile.y0; y < tile.y1; ++y) {
        for (int x = tile.x0; x < tile.x1; ++x) {
            Color accumulated{0.0, 0.0, 0.0};
            // Global index (full image width), so a pixel's random numbers do
            // not depend on which tile it is in.
            const std::uint32_t pixel_index =
                static_cast<std::uint32_t>(y) * static_cast<std::uint32_t>(config.width)
                + static_cast<std::uint32_t>(x);

            for (int sample = 0; sample < config.samples_per_pixel; ++sample) {
                // One sequence per camera sample: the result does not depend
                // on the order in which pixels are rendered.
                Sampler sampler = Sampler::for_sample(
                    config.seed, pixel_index, static_cast<std::uint32_t>(sample));
                double offset_x = 0.0;
                double offset_y = 0.0;

                // Preserve the existing center-ray reference at one sample.
                if (config.samples_per_pixel > 1) {
                    offset_x = sampler.next_1d() - 0.5;
                    offset_y = sampler.next_1d() - 0.5;
                }

                const Ray camera_ray =
                    camera.ray_for_pixel(x, y, offset_x, offset_y);
                accumulated += integrator.trace(camera_ray, sampler, counters);
            }

            image.set_pixel(
                x, y,
                accumulated / static_cast<double>(config.samples_per_pixel));
        }
    }
}

}  // namespace

std::vector<Tile> make_tiles(int width, int height, int tile_size) {
    if (width <= 0 || height <= 0 || tile_size <= 0) {
        throw std::invalid_argument("make_tiles: width, height and tile_size must be positive");
    }
    const int columns = (width + tile_size - 1) / tile_size;  // ceil(width / tile_size)
    const int rows = (height + tile_size - 1) / tile_size;
    std::vector<Tile> tiles;
    tiles.reserve(static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows));

    for (int y0 = 0; y0 < height; y0 += tile_size) {
        for (int x0 = 0; x0 < width; x0 += tile_size) {
            tiles.push_back(Tile{x0, y0,
                                 std::min(x0 + tile_size, width),     // clip right edge
                                 std::min(y0 + tile_size, height)});  // clip bottom edge
        }
    }
    return tiles;
}

Image render(const Scene& scene, const RenderConfig& config,
             const RenderProgressCallback& progress_callback,
             RenderCounters* counters) {
    Image image(config.width, config.height);
    const Camera camera(config.width, config.height, config.vertical_fov_degrees,
                        config.camera_position, config.camera_target, config.camera_up);
    if (config.samples_per_pixel <= 0) {
        throw std::invalid_argument("samples_per_pixel must be positive");
    }

    const PathIntegrator integrator{scene, config.max_bounces};
    const std::vector<Tile> tiles = make_tiles(config.width, config.height, config.tile_size);
    const int tile_count = static_cast<int>(tiles.size());
    RenderCounters local_counters;

    if (progress_callback) {
        progress_callback(0, tile_count);
    }

    for (int i = 0; i < tile_count; ++i) {
        render_tile(tiles[static_cast<std::size_t>(i)], camera, integrator, config, image,
                    local_counters);
        if (progress_callback) {
            progress_callback(i + 1, tile_count);
        }
    }

    if (counters) {
        counters->rays += local_counters.rays;
        counters->traversal += local_counters.traversal;
    }
    return image;
}

}  // namespace pathtracer
