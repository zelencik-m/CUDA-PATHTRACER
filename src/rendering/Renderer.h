#pragma once

#include <functional>
#include <vector>

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "rendering/RenderStats.h"
#include "scene/Scene.h"

namespace pathtracer {

// Pixels [x0, x1) x [y0, y1): x1 and y1 are one past the end.
struct Tile {
    int x0;
    int y0;
    int x1;
    int y1;
};

// Splits the image into tile_size x tile_size tiles in row-major order.
// Tiles on the right and bottom edges are clipped to the image.
[[nodiscard]] std::vector<Tile> make_tiles(int width, int height, int tile_size);

using RenderProgressCallback = std::function<void(int completed_tiles, int total_tiles)>;

// Renders with config.threads workers. The image and the counters do not depend
// on config.threads or config.tile_size. progress_callback is only called on the
// calling thread. When counters is non-null, the work performed is added to it.
[[nodiscard]] Image render(
    const Scene& scene, const RenderConfig& config,
    const RenderProgressCallback& progress_callback = {},
    RenderCounters* counters = nullptr);

}  // namespace pathtracer
