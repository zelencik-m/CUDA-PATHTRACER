#pragma once

#include "image/Image.h"
#include "rendering/RenderConfig.h"
#include "scene/Scene.h"

namespace pathtracer {

[[nodiscard]] Image render(const Scene& scene, const RenderConfig& config);

}  // namespace pathtracer
