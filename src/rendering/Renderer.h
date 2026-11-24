#pragma once

#include <functional>

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "rendering/RenderStats.h"
#include "scene/Scene.h"

namespace pathtracer {

using RenderProgressCallback = std::function<void(int completed_rows, int total_rows)>;

// When counters is non-null, the work performed is added to it.
[[nodiscard]] Image render(
    const Scene& scene, const RenderConfig& config,
    const RenderProgressCallback& progress_callback = {},
    RenderCounters* counters = nullptr);

}  // namespace pathtracer
