#pragma once

#include <filesystem>

#include "geometry/TriangleMesh.h"

namespace pathtracer {

// Loads positions and faces from an OBJ file. Every generated triangle uses
// material_id; texture coordinates and normals are not stored by TriangleMesh.
// Faces with more than three vertices must be planar and convex and are
// triangulated as a fan. Throws std::runtime_error for file errors and
// std::invalid_argument for malformed or unsupported geometry.
[[nodiscard]] TriangleMesh load_obj(
    const std::filesystem::path& path, MaterialId material_id);

}  // namespace pathtracer
