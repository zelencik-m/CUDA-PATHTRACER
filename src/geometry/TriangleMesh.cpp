#include "geometry/TriangleMesh.h"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "geometry/TriangleIntersection.h"

namespace pathtracer {

TriangleMesh::TriangleMesh(std::vector<Point3> vertices,
                           std::vector<Face> faces,
                           MaterialId material_id)
    : vertices_(std::move(vertices)), faces_(std::move(faces)),
      material_id_(material_id) {
    for (const Point3& vertex : vertices_) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(vertex[axis])) {
                throw std::invalid_argument("mesh vertices must be finite");
            }
        }
    }

    face_normals_.reserve(faces_.size());
    for (std::size_t face_index = 0; face_index < faces_.size(); ++face_index) {
        const Face& face = faces_[face_index];
        for (const std::size_t index : face) {
            if (index >= vertices_.size()) {
                throw std::invalid_argument("mesh face " +
                    std::to_string(face_index) + " index is out of range");
            }
        }
        try {
            face_normals_.push_back(triangle_normal(
                vertices_[face[0]], vertices_[face[1]], vertices_[face[2]]));
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("mesh face " +
                std::to_string(face_index) + " is degenerate");
        }
    }
}

HitRecord TriangleMesh::intersect(
    const Ray& ray, double t_min, double t_max) const noexcept {
    HitRecord closest_hit;
    for (std::size_t i = 0; i < faces_.size(); ++i) {
        const HitRecord candidate = intersect_face(i, ray, t_min, t_max);
        if (candidate.hit) {
            closest_hit = candidate;
            t_max = candidate.t;
        }
    }
    return closest_hit;
}

std::size_t TriangleMesh::primitive_count() const noexcept {
    return faces_.size();
}

Aabb TriangleMesh::primitive_bounds(std::size_t index) const noexcept {
    assert(index < faces_.size());
    Aabb bounds;
    for (const std::size_t vertex : faces_[index]) {
        bounds.expand(vertices_[vertex]);
    }
    return bounds;
}

HitRecord TriangleMesh::intersect_primitive(
    std::size_t index, const Ray& ray, double t_min, double t_max) const noexcept {
    assert(index < faces_.size());
    return intersect_face(index, ray, t_min, t_max);
}

HitRecord TriangleMesh::intersect_face(
    std::size_t index, const Ray& ray, double t_min, double t_max) const noexcept {
    const Face& face = faces_[index];
    const auto t = intersect_triangle(
        ray, t_min, t_max,
        vertices_[face[0]], vertices_[face[1]], vertices_[face[2]]);
    if (!t) {
        return {};
    }

    HitRecord record;
    record.hit = true;
    record.t = *t;
    record.point = ray.at(*t);
    record.material_id = material_id_;
    record.set_face_normal(ray, face_normals_[index]);
    return record;
}

MaterialId TriangleMesh::material_id() const noexcept {
    return material_id_;
}

const std::vector<Point3>& TriangleMesh::vertices() const noexcept {
    return vertices_;
}

const std::vector<TriangleMesh::Face>& TriangleMesh::faces() const noexcept {
    return faces_;
}

}  // namespace pathtracer
