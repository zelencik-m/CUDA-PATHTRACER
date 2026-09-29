#pragma once

#include <filesystem>

#include "rendering/RenderConfig.h"
#include "scene/Scene.h"

namespace pathtracer {

struct LoadedScene {
    Scene scene;
    // Camera fields are stored in the render config alongside output settings.
    RenderConfig camera;
};

// Loads materials, geometry, and camera settings from a JSON scene. OBJ paths
// are resolved relative to the JSON file, making scenes independent of cwd.
[[nodiscard]] LoadedScene load_scene(const std::filesystem::path& path);

}  // namespace pathtracer
