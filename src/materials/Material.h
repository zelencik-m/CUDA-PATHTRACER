#pragma once

#include <cstddef>
#include <limits>
#include <variant>

#include "materials/Lambertian.h"

namespace pathtracer {

using Material = std::variant<Lambertian>;
using MaterialId = std::size_t;

inline constexpr MaterialId invalid_material_id =
    std::numeric_limits<MaterialId>::max();

}  // namespace pathtracer
