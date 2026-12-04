#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "math/Vec3.h"

namespace pathtracer {

// An indexed triangle mesh as loaded from a file. It is not rendered
// directly: Scene::add_mesh validates it and copies each face into a Triangle.
struct Mesh {
    using Face = std::array<std::size_t, 3>;

    std::vector<Point3> vertices;
    std::vector<Face> faces;
};

}  // namespace pathtracer
