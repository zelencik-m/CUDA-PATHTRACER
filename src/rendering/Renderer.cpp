#include "rendering/Renderer.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <future>
#include <optional>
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

// Hands out each tile index exactly once, to whichever thread asks first.
class TileQueue {
public:
    explicit TileQueue(int tile_count) : tile_count_{tile_count} {}

    // The next unclaimed tile, or nothing when all tiles are taken. Relaxed is
    // enough: the counter only hands out unique numbers and publishes no data.
    std::optional<int> claim() {
        const int t = next_.fetch_add(1, std::memory_order_relaxed);
        return t < tile_count_ ? std::optional<int>{t} : std::nullopt;
    }

private:
    int tile_count_;
    std::atomic<int> next_{0};
};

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
    if (config.samples_per_pixel <= 0) {
        throw std::invalid_argument("samples_per_pixel must be positive");
    }
    if (config.threads <= 0) {
        throw std::invalid_argument("threads must be positive");
    }
    Image image(config.width, config.height);
    const Camera camera(config.width, config.height, config.vertical_fov_degrees,
                        config.camera_position, config.camera_target, config.camera_up);
    const PathIntegrator integrator{scene, config.max_bounces};
    const std::vector<Tile> tiles = make_tiles(config.width, config.height, config.tile_size);
    const int tile_count = static_cast<int>(tiles.size());

    TileQueue queue{tile_count};
    std::atomic<int> tiles_done{0};

    // One worker: render tiles until none are left, return what it counted.
    // Each pixel belongs to one tile and each tile to one worker, so workers
    // never write the same pixel.
    auto worker = [&](bool reports_progress) {
        RenderCounters counted;
        while (const std::optional<int> t = queue.claim()) {
            render_tile(tiles[static_cast<std::size_t>(*t)], camera, integrator, config,
                        image, counted);
            const int done = tiles_done.fetch_add(1, std::memory_order_relaxed) + 1;
            if (reports_progress && progress_callback) {
                progress_callback(done, tile_count);
            }
        }
        return counted;
    };

    if (progress_callback) {
        progress_callback(0, tile_count);
    }

    // Helpers run on new threads. The calling thread works too, and is the only
    // one that reports progress, so the callback needs no lock. More threads
    // than tiles would have nothing to do.
    const int thread_count = std::min(config.threads, tile_count);
    std::vector<std::future<RenderCounters>> helpers;
    helpers.reserve(static_cast<std::size_t>(thread_count - 1));
    for (int i = 1; i < thread_count; ++i) {
        helpers.push_back(std::async(std::launch::async, worker, false));
    }
    RenderCounters total = worker(true);
    // get() waits for the helper, returns its counters, and rethrows if it
    // threw. After get(), everything the helper wrote (its pixels) is visible
    // here. If anything above throws, ~future still waits for each helper,
    // so none outlives the locals it uses.
    for (std::future<RenderCounters>& helper : helpers) {
        total += helper.get();
    }

    // Helpers may finish the last tiles after the caller's last report.
    if (progress_callback) {
        progress_callback(tile_count, tile_count);
    }
    if (counters) {
        *counters += total;
    }
    return image;
}

}  // namespace pathtracer
