#include <cassert>

#include "geometry/Ray.h"

int main() {
    using pathtracer::Point3;
    using pathtracer::Ray;
    using pathtracer::Vec3;

    const Ray ray{
        Point3{1.0, 2.0, 3.0},
        Vec3{2.0, 0.0, -1.0},
    };

    assert(ray.at(0.0) == Point3(1.0, 2.0, 3.0));
    assert(ray.at(1.0) == Point3(3.0, 2.0, 2.0));
    assert(ray.at(2.0) == Point3(5.0, 2.0, 1.0));
    assert(ray.at(-1.0) == Point3(-1.0, 2.0, 4.0));
}