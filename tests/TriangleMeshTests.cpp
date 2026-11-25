#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleIntersection.h"
#include "geometry/TriangleMesh.h"
#include "scene/Scene.h"

namespace {

bool same_hit(const pathtracer::HitRecord& lhs, const pathtracer::HitRecord& rhs) {
    if (lhs.hit != rhs.hit) return false;
    if (!lhs.hit) return true;
    return lhs.t == rhs.t && lhs.point == rhs.point && lhs.normal == rhs.normal
        && lhs.front_face == rhs.front_face && lhs.material_id == rhs.material_id;
}

}  // namespace

int main() {
    using namespace pathtracer;
    constexpr MaterialId material = 3;
    const double infinity = std::numeric_limits<double>::infinity();
    const Point3 a{-1.0, -1.0, -4.0};
    const Point3 b{1.0, -1.0, -4.0};
    const Point3 c{0.0, 1.0, -4.0};
    const Point3 near_a{-1.0, -1.0, -2.0};
    const Point3 near_b{1.0, -1.0, -2.0};
    const Point3 near_c{0.0, 1.0, -2.0};
    const Ray ray{Point3{}, Vec3{0.0, 0.0, -1.0}};

    // The standalone primitive and indexed mesh share the same edge-based
    // solve, including direction scaling, boundary inclusion, and t interval.
    const Triangle standalone{a, b, c, material};
    const auto shared_t = intersect_triangle(ray, 0.0, infinity, a, b, c);
    assert(shared_t && *shared_t == 4.0);
    assert(!intersect_triangle(ray, 0.0, 4.0, a, b, c));
    assert(!intersect_triangle(
        Ray{Point3{}, Vec3{1.0, 0.0, 0.0}}, 0.0, infinity, a, b, c));

    const std::vector<Point3> vertices{a, b, c, near_a, near_b, near_c};
    const std::vector<TriangleMesh::Face> faces{{0, 1, 2}, {3, 4, 5}};
    const TriangleMesh mesh{vertices, faces, material};
    assert(mesh.vertices().size() == 6);
    assert(mesh.faces().size() == 2);
    assert(mesh.material_id() == material);

    const TriangleMesh first_face{vertices, {{0, 1, 2}}, material};
    const auto mesh_hit = first_face.intersect(ray, 0.0, infinity);
    const auto standalone_hit = standalone.intersect(ray, 0.0, infinity);
    assert(mesh_hit.hit && standalone_hit.hit);
    assert(mesh_hit.t == standalone_hit.t);
    assert(mesh_hit.point == standalone_hit.point);
    assert(mesh_hit.normal == standalone_hit.normal);
    assert(mesh_hit.front_face == standalone_hit.front_face);
    assert(mesh_hit.material_id == material);
    // The nearer face wins regardless of face array order.
    const Hittable& hittable = mesh;
    const auto forward_order_hit = hittable.intersect(ray, 0.0, infinity);
    assert(forward_order_hit.hit && forward_order_hit.t == 2.0);
    const TriangleMesh reversed_order{vertices, {{3, 4, 5}, {0, 1, 2}}, material};
    const auto nearest_hit = reversed_order.intersect(ray, 0.0, infinity);
    assert(nearest_hit.hit && nearest_hit.t == 2.0);

    // A single indexed face agrees with standalone Triangle for front/back
    // rays, edge hits, and a non-unit ray direction.
    const TriangleMesh one_face{{a, b, c}, {{0, 1, 2}}, material};
    const TriangleMesh::Face one = one_face.faces()[0];
    const Triangle equivalent{one_face.vertices()[one[0]],
                              one_face.vertices()[one[1]],
                              one_face.vertices()[one[2]], material};
    for (const Ray& probe : {
             Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -2.0}},
             Ray{Point3{0.0, 0.0, -6.0}, Vec3{0.0, 0.0, 1.0}},
             Ray{Point3{-1.0, -1.0, 0.0}, Vec3{0.0, 0.0, -1.0}}}) {
        const HitRecord indexed = one_face.intersect(probe, 0.0, infinity);
        const HitRecord direct = equivalent.intersect(probe, 0.0, infinity);
        assert(indexed.hit == direct.hit);
        if (indexed.hit) {
            assert(indexed.t == direct.t);
            assert(indexed.normal == direct.normal);
        }
    }

    bool threw = false;
    try {
        static_cast<void>(TriangleMesh{{a, b, c}, {{0, 1, 3}}, material});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        static_cast<void>(TriangleMesh{
            {a, b, c, Point3{0.0, 0.0, std::numeric_limits<double>::quiet_NaN()}},
            {{0, 1, 2}}, material});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        static_cast<void>(TriangleMesh{{a, b, a}, {{0, 1, 2}}, material});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        static_cast<void>(TriangleMesh{
            {a, b, Point3{0.0, 1.0, -std::numeric_limits<double>::infinity()}},
            {{0, 1, 2}}, material});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    // Empty indexed geometry is a valid no-op hittable.
    const TriangleMesh empty{{}, {}, material};
    assert(!empty.intersect(ray, 0.0, infinity).hit);
    assert(empty.vertices().empty() && empty.faces().empty());

    Scene scene;
    const MaterialId scene_material = scene.add_material(
        Lambertian{Color{0.3, 0.4, 0.5}});
    scene.add_hittable(TriangleMesh{
        {a, b, c, near_a, near_b, near_c}, {{0, 1, 2}, {3, 4, 5}},
        scene_material});
    assert(scene.hittables().size() == 1);
    const auto scene_hit = scene.intersect(ray, 0.0, infinity);
    assert(scene_hit.hit && scene_hit.t == 2.0);
    assert(scene_hit.material_id == scene_material);

    threw = false;
    try {
        scene.add_hittable(TriangleMesh{{a, b, c}, {{0, 1, 2}},
                                        invalid_material_id});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    assert(scene.hittables().size() == 1);

    // A closed tetrahedron checks mesh traversal against independent
    // standalone triangles for rays entering from outside and starting inside.
    const std::vector<Point3> tetra_vertices{
        {-1.0, -1.0, -3.0}, {1.0, -1.0, -3.0},
        {0.0, 1.0, -3.0}, {0.0, -0.1, -1.0}};
    const std::vector<TriangleMesh::Face> tetra_faces{
        {0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
    const TriangleMesh tetra{tetra_vertices, tetra_faces, material};
    for (const Ray& tetra_ray : {
             Ray{Point3{0.2, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}},
             Ray{Point3{0.0, -0.5, -2.5}, Vec3{0.0, 0.0, 1.0}}}) {
        HitRecord expected;
        double closest_t = infinity;
        for (const auto& face : tetra_faces) {
            const Triangle face_triangle{
                tetra_vertices[face[0]], tetra_vertices[face[1]],
                tetra_vertices[face[2]], material};
            const HitRecord candidate = face_triangle.intersect(
                tetra_ray, 0.0, closest_t);
            if (candidate.hit) {
                expected = candidate;
                closest_t = candidate.t;
            }
        }
        const HitRecord actual = tetra.intersect(tetra_ray, 0.0, infinity);
        assert(expected.hit && actual.hit);
        assert(actual.t == expected.t);
        assert(actual.point == expected.point);
        assert(actual.normal == expected.normal);
        assert(actual.front_face == expected.front_face);
    }

    // Standalone triangles and meshes participate in the same insertion-order
    // closest-hit search.
    scene.add_hittable(Triangle{
        Point3{-1.0, -1.0, -1.0}, Point3{1.0, -1.0, -1.0},
        Point3{0.0, 1.0, -1.0}, scene_material});
    const HitRecord mixed_hit = scene.intersect(ray, 0.0, infinity);
    assert(mixed_hit.hit && mixed_hit.t == 1.0);
    assert(mixed_hit.material_id == scene_material);

    scene.add_hittable(Sphere{Point3{0.0, 0.0, -0.5}, 0.25, scene_material});
    assert(scene.intersect(ray, 0.0, infinity).t == 0.25);
    // Raising t_min excludes the sphere and standalone triangle, leaving
    // the mesh as the closest geometry in this same mixed scene.
    const auto mixed_mesh_hit = scene.intersect(ray, 1.5, infinity);
    assert(mixed_mesh_hit.hit && mixed_mesh_hit.t == 2.0);

    // Primitive interface: one primitive per face, called through the base
    // class so a mismatched signature (no override) would be caught.
    const Hittable& mesh_hittable = mesh;
    assert(mesh_hittable.primitive_count() == mesh.faces().size());
    for (std::size_t i = 0; i < mesh.faces().size(); ++i) {
        const Aabb bounds = mesh_hittable.primitive_bounds(i);
        for (const std::size_t vertex : mesh.faces()[i]) {
            Aabb point_box;
            point_box.expand(mesh.vertices()[vertex]);
            assert(bounds.contains(point_box));
        }
    }
    const Aabb far_bounds = mesh_hittable.primitive_bounds(0);
    assert((far_bounds.min == std::array<double, 3>{-1.0, -1.0, -4.0}));
    assert((far_bounds.max == std::array<double, 3>{1.0, 1.0, -4.0}));

    // Each face on its own: face 0 at z = -4, face 1 at z = -2, and each
    // matches a standalone triangle with the same vertices.
    const HitRecord far_face = mesh_hittable.intersect_primitive(0, ray, 0.0, infinity);
    const HitRecord near_face = mesh_hittable.intersect_primitive(1, ray, 0.0, infinity);
    assert(far_face.hit && far_face.t == 4.0);
    assert(near_face.hit && near_face.t == 2.0);
    assert(same_hit(far_face, standalone.intersect(ray, 0.0, infinity)));
    assert(same_hit(near_face, Triangle{near_a, near_b, near_c, material}
                                   .intersect(ray, 0.0, infinity)));
    // t_max clips a single face just like the whole mesh.
    assert(!mesh_hittable.intersect_primitive(1, ray, 0.0, 2.0).hit);

    // Closest hit over intersect_primitive(i) for all faces, with the same
    // shrinking t_max a BVH leaf will use, equals the brute-force loop exactly.
    for (const TriangleMesh* candidate_mesh : {&mesh, &reversed_order, &tetra}) {
        for (const Ray& probe : {
                 ray,
                 Ray{Point3{0.2, -0.3, 1.0}, Vec3{0.0, 0.0, -1.0}},
                 Ray{Point3{0.0, 0.0, -6.0}, Vec3{0.05, 0.1, 1.0}},
                 Ray{Point3{0.1, 0.1, 0.1}, Vec3{1.0, 0.7, -0.3}},
                 Ray{Point3{5.0, 5.0, 5.0}, Vec3{0.0, 0.0, 1.0}}}) {
            HitRecord closest;
            double t_max = infinity;
            for (std::size_t i = 0; i < candidate_mesh->primitive_count(); ++i) {
                const HitRecord hit = candidate_mesh->intersect_primitive(i, probe, 0.0, t_max);
                if (hit.hit) {
                    closest = hit;
                    t_max = hit.t;
                }
            }
            assert(same_hit(closest, candidate_mesh->intersect(probe, 0.0, infinity)));
        }
    }
}
