#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "geometry/Mesh.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleTransform.h"
#include "scene/Scene.h"

namespace {

using namespace pathtracer;

bool same_triangle(const Triangle& lhs, const Triangle& rhs) {
    return lhs.a == rhs.a && lhs.b == rhs.b && lhs.c == rhs.c && lhs.normal == rhs.normal
        && lhs.material_id == rhs.material_id;
}

bool same_hit(const HitRecord& lhs, const HitRecord& rhs) {
    if (lhs.hit != rhs.hit) return false;
    if (!lhs.hit) return true;
    return lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
        && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id;
}

template <typename Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    const double infinity = std::numeric_limits<double>::infinity();
    const Point3 a{-1.0, -1.0, -4.0};
    const Point3 b{1.0, -1.0, -4.0};
    const Point3 c{0.0, 1.0, -4.0};
    const Point3 near_a{-1.0, -1.0, -2.0};
    const Point3 near_b{1.0, -1.0, -2.0};
    const Point3 near_c{0.0, 1.0, -2.0};
    const Ray ray{Point3{}, Vec3{0.0, 0.0, -1.0}};

    Scene scene;
    const MaterialId material = scene.add_material(Lambertian{Color{0.3, 0.4, 0.5}});

    // Each face becomes one self-contained triangle, in face order, with the
    // same vertices and normal as a standalone triangle.
    const Mesh two_faces{.vertices = {a, b, c, near_a, near_b, near_c},
                         .faces = {{0, 1, 2}, {3, 4, 5}}};
    scene.add_mesh(two_faces, material);
    assert(scene.object_count() == 1);
    assert(scene.primitive_count() == 2 && scene.triangles().size() == 2);
    assert(same_triangle(scene.triangles()[0], make_triangle(a, b, c, material)));
    assert(same_triangle(scene.triangles()[1], make_triangle(near_a, near_b, near_c, material)));

    // The nearer face wins regardless of face order.
    const HitRecord forward_hit = scene.intersect(ray, 0.0, infinity);
    assert(forward_hit.hit && forward_hit.t == 2.0 && forward_hit.material_id == material);
    Scene reversed;
    const MaterialId reversed_material = reversed.add_material(Lambertian{Color{}});
    reversed.add_mesh(Mesh{.vertices = two_faces.vertices, .faces = {{3, 4, 5}, {0, 1, 2}}},
                      reversed_material);
    const HitRecord reversed_hit = reversed.intersect(ray, 0.0, infinity);
    assert(reversed_hit.hit && reversed_hit.t == 2.0);
    assert(reversed.intersect(ray, 2.5, infinity).t == 4.0);

    // Invalid meshes throw and add nothing.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Mesh invalid_meshes[] = {
        {.vertices = {a, b, c}, .faces = {{0, 1, 3}}},                          // index range
        {.vertices = {a, b, c, Point3{0.0, 0.0, nan}}, .faces = {{0, 1, 2}}},   // unused NaN
        {.vertices = {a, b, a}, .faces = {{0, 1, 2}}},                          // zero area
        {.vertices = {a, b, Point3{0.0, 1.0, -infinity}}, .faces = {{0, 1, 2}}},
        // The first face is valid: the mesh must still be rejected as a whole.
        {.vertices = {a, b, c}, .faces = {{0, 1, 2}, {0, 0, 1}}},
    };
    for (const Mesh& invalid : invalid_meshes) {
        assert(throws_invalid_argument([&] { scene.add_mesh(invalid, material); }));
    }
    assert(throws_invalid_argument([&] { scene.add_mesh(two_faces, invalid_material_id); }));
    assert(scene.object_count() == 1 && scene.triangles().size() == 2);

    // An empty mesh is a valid object without primitives.
    scene.add_mesh(Mesh{}, material);
    assert(scene.object_count() == 2 && scene.primitive_count() == 2);

    // A closed tetrahedron: the scene's closest hit matches standalone
    // triangles for rays entering from outside and starting inside.
    const std::vector<Point3> tetra_vertices{
        {-1.0, -1.0, -3.0}, {1.0, -1.0, -3.0}, {0.0, 1.0, -3.0}, {0.0, -0.1, -1.0}};
    const std::vector<Mesh::Face> tetra_faces{{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
    Scene tetra;
    const MaterialId tetra_material = tetra.add_material(Lambertian{Color{}});
    tetra.add_mesh(Mesh{.vertices = tetra_vertices, .faces = tetra_faces}, tetra_material);
    for (const Ray& tetra_ray : {
             Ray{Point3{0.2, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}},
             Ray{Point3{0.0, -0.5, -2.5}, Vec3{0.0, 0.0, 1.0}}}) {
        HitRecord expected;
        double closest_t = infinity;
        for (const auto& face : tetra_faces) {
            const Triangle triangle = make_triangle(
                tetra_vertices[face[0]], tetra_vertices[face[1]], tetra_vertices[face[2]],
                tetra_material);
            const double t = intersect_triangle(
                make_triangle_transform(triangle), tetra_ray, 0.0, closest_t);
            if (t != no_hit) {
                expected = triangle_hit_record(triangle, tetra_ray, t);
                closest_t = t;
            }
        }
        assert(expected.hit);
        assert(same_hit(tetra.intersect(tetra_ray, 0.0, infinity), expected));
        tetra.build_bvh(1);
        assert(same_hit(tetra.intersect(tetra_ray, 0.0, infinity), expected));
    }

    // Standalone triangles, spheres and meshes share one closest-hit search.
    scene.add_triangle(Point3{-1.0, -1.0, -1.0}, Point3{1.0, -1.0, -1.0},
                       Point3{0.0, 1.0, -1.0}, material);
    const HitRecord mixed_hit = scene.intersect(ray, 0.0, infinity);
    assert(mixed_hit.hit && mixed_hit.t == 1.0);
    scene.add_sphere(Point3{0.0, 0.0, -0.5}, 0.25, material);
    assert(scene.intersect(ray, 0.0, infinity).t == 0.25);
    // Raising t_min excludes the sphere and standalone triangle.
    const HitRecord mixed_mesh_hit = scene.intersect(ray, 1.5, infinity);
    assert(mixed_mesh_hit.hit && mixed_mesh_hit.t == 2.0);
    assert(scene.object_count() == 4 && scene.primitive_count() == 4);
}
