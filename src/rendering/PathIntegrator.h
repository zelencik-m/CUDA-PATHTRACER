#pragma once

#include "geometry/Ray.h"
#include "image/Color.h"
#include "rendering/RenderStats.h"

namespace pathtracer {

class Sampler;
class Scene;

class PathIntegrator {
public:
    PathIntegrator(const Scene& scene, int max_bounces);

    // Traces one camera sample and returns a linear RGB radiance estimate.
    [[nodiscard]] Color trace(const Ray& camera_ray, Sampler& sampler) const;

    // Same as above, and adds the work performed to counters.
    [[nodiscard]] Color trace(
        const Ray& camera_ray, Sampler& sampler, RenderCounters& counters) const;

private:
    const Scene& scene_;
    int max_bounces_;
};

}  // namespace pathtracer
