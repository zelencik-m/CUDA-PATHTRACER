#pragma once

#include <filesystem>

#include "geometry/Mesh.h"

namespace pathtracer {

// Loads positions and faces from an OBJ file; texture coordinates and normals
// are ignored. Degenerate triangles are rejected later, by Scene::add_mesh.
// Faces with more than three vertices must be planar and convex and are
// triangulated as a fan. Throws std::runtime_error for file errors and
// std::invalid_argument for malformed or unsupported geometry.
[[nodiscard]] Mesh load_obj(const std::filesystem::path& path);

}  // namespace pathtracer
