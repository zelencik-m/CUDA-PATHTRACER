#pragma once

#include "geometry/Ray.h"
#include "image/Color.h"

namespace pathtracer {

class Sampler;
class Scene;

class PathIntegrator {
public:
    PathIntegrator(const Scene& scene, int max_bounces);

    // Traces one camera sample and returns a linear RGB radiance estimate.
    [[nodiscard]] Color trace(const Ray& camera_ray, Sampler& sampler) const;

private:
    const Scene& scene_;
    int max_bounces_;
};

}  // namespace pathtracer
