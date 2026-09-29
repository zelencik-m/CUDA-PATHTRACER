#pragma once

#include <cstddef>
#include <limits>
#include <variant>

#include "materials/Dielectric.h"
#include "materials/Emission.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"

namespace pathtracer {

using Material = std::variant<Lambertian, Metal, Dielectric, Emission>;
using MaterialId = std::size_t;

inline constexpr MaterialId invalid_material_id =
    std::numeric_limits<MaterialId>::max();

}  // namespace pathtracer
