#include "scene/Scene.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace pathtracer {

MaterialId Scene::add_material(Material material) {
    materials_.push_back(std::move(material));
    return materials_.size() - 1;
}

const Material& Scene::material(MaterialId id) const {
    return materials_.at(id);
}

std::span<const Material> Scene::materials() const noexcept {
    return materials_;
}

void Scene::check_material(MaterialId material_id) const {
    if (material_id >= materials_.size()) {
        throw std::invalid_argument("object references an unknown material");
    }
}

void Scene::geometry_changed() noexcept {
    ++object_count_;
    // The BVH no longer covers every primitive.
    bvh_ = Bvh{};
    has_bvh_ = false;
}

void Scene::add_sphere(const Point3& center, double radius, MaterialId material_id) {
    if (radius <= 0.0) {
        throw std::invalid_argument("sphere radius must be positive");
    }
    check_material(material_id);
    spheres_.push_back(Sphere{.center = center, .radius = radius, .material_id = material_id});
    geometry_changed();
}

void Scene::add_triangle(const Point3& a, const Point3& b, const Point3& c,
                         MaterialId material_id) {
    check_material(material_id);
    const Triangle triangle = make_triangle(a, b, c, material_id);
    append_triangles({&triangle, 1});
    geometry_changed();
}

void Scene::add_mesh(const Mesh& mesh, MaterialId material_id) {
    check_material(material_id);
    for (const Point3& vertex : mesh.vertices) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(vertex[axis])) {
                throw std::invalid_argument("mesh vertices must be finite");
            }
        }
    }

    // Validate every face before appending, so a bad mesh adds nothing.
    std::vector<Triangle> triangles;
    triangles.reserve(mesh.faces.size());
    for (std::size_t face_index = 0; face_index < mesh.faces.size(); ++face_index) {
        const Mesh::Face& face = mesh.faces[face_index];
        for (const std::size_t index : face) {
            if (index >= mesh.vertices.size()) {
                throw std::invalid_argument("mesh face " +
                    std::to_string(face_index) + " index is out of range");
            }
        }
        try {
            triangles.push_back(make_triangle(mesh.vertices[face[0]], mesh.vertices[face[1]],
                                              mesh.vertices[face[2]], material_id));
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("mesh face " +
                std::to_string(face_index) + " is degenerate");
        }
    }

    append_triangles(triangles);
    geometry_changed();
}

static_assert(std::is_trivially_copyable_v<Triangle>);
static_assert(std::is_trivially_copyable_v<TriangleTransform>);

namespace {

// reserve(size() + extra) on every append would reallocate, and copy all
// earlier elements, for every mesh: O(meshes²) copying. Doubling the capacity
// keeps appends amortized O(1) per element, as push_back would.
template <typename T>
void reserve_for_append(std::vector<T>& vector, std::size_t extra) {
    const std::size_t needed = vector.size() + extra;
    if (needed > vector.capacity()) {
        vector.reserve(std::max(needed, 2 * vector.capacity()));
    }
}

}  // namespace

void Scene::append_triangles(std::span<const Triangle> triangles) {
    // Both reserves can throw; nothing after them can (no reallocation, and
    // both element types are trivially copyable). So on failure neither array
    // has changed (only, perhaps, its capacity), and they never differ in size.
    reserve_for_append(triangles_, triangles.size());
    reserve_for_append(triangle_transforms_, triangles.size());
    for (const Triangle& triangle : triangles) {
        triangles_.push_back(triangle);
        triangle_transforms_.push_back(make_triangle_transform(triangle));
    }
}

void Scene::build_bvh(std::uint32_t max_leaf_size, int threads) {
    bvh_.build(geometry(), max_leaf_size, threads);
    has_bvh_ = true;
}

bool Scene::has_bvh() const noexcept {
    return has_bvh_;
}

const Bvh& Scene::bvh() const noexcept {
    return bvh_;
}

HitRecord Scene::intersect(const Ray& ray, double t_min, double t_max) const noexcept {
    TraversalCounters unused;
    return intersect(ray, t_min, t_max, unused);
}

HitRecord Scene::intersect(const Ray& ray, double t_min, double t_max,
                           TraversalCounters& counters) const noexcept {
    if (has_bvh_) {
        return bvh_.intersect(geometry(), ray, t_min, t_max, counters);
    }
    counters.primitive_tests += primitive_count();
    return intersect_brute_force(ray, t_min, t_max);
}

HitRecord Scene::intersect_brute_force(
    const Ray& ray, double t_min, double t_max) const noexcept {
    PrimitiveRef closest{};
    bool found = false;

    for (std::size_t i = 0; i < spheres_.size(); ++i) {
        const double t = intersect_sphere(spheres_[i], ray, t_min, t_max);
        if (t != no_hit) {
            closest = {PrimitiveKind::sphere, static_cast<std::uint32_t>(i)};
            found = true;
            t_max = t;
        }
    }
    for (std::size_t i = 0; i < triangles_.size(); ++i) {
        const double t = intersect_triangle(triangle_transforms_[i], ray, t_min, t_max);
        if (t != no_hit) {
            closest = {PrimitiveKind::triangle, static_cast<std::uint32_t>(i)};
            found = true;
            t_max = t;
        }
    }

    return found ? make_hit_record(geometry(), closest, ray, t_max) : HitRecord{};
}

std::span<const Sphere> Scene::spheres() const noexcept {
    return spheres_;
}

std::span<const Triangle> Scene::triangles() const noexcept {
    return triangles_;
}

GeometryView Scene::geometry() const noexcept {
    return GeometryView{
        .spheres = spheres_, .triangles = triangles_, .triangle_transforms = triangle_transforms_};
}

std::size_t Scene::object_count() const noexcept {
    return object_count_;
}

std::size_t Scene::primitive_count() const noexcept {
    return spheres_.size() + triangles_.size();
}

}  // namespace pathtracer
