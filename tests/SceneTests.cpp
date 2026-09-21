#include <cassert>
#include <cmath>

#include "scene/Scene.h"

namespace {

bool approximately_equal(double lhs, double rhs, double tolerance = 1e-12) {
    return std::abs(lhs - rhs) <= tolerance;
}

}  // namespace

int main() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Scene;
    using pathtracer::Sphere;
    using pathtracer::Vec3;

    const Ray forward_ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}};

    const Scene empty_scene;
    assert(!empty_scene.intersect(forward_ray).hit);

    Scene scene;
    scene.add_sphere(Sphere{Point3{0.0, 0.0, -3.0}, 0.5});
    scene.add_sphere(Sphere{Point3{0.0, 0.0, -1.0}, 0.5});

    assert(scene.spheres().size() == 2);

    const auto closest_hit = scene.intersect(forward_ray);
    assert(closest_hit.hit);
    assert(approximately_equal(closest_hit.t, 0.5));
    assert(closest_hit.point == Point3(0.0, 0.0, -0.5));
}
