#pragma once

#include "image/Color.h"

namespace pathtracer {

// A two-sided light source with constant linear RGB radiance and no scattering.
struct Emission {
    Color radiance;
};

}  // namespace pathtracer
