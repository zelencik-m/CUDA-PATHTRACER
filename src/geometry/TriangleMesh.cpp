#include "geometry/TriangleMesh.h"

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
        const Face& face = faces_[i];
        const Point3& a = vertices_[face[0]];
        const Point3& b = vertices_[face[1]];
        const Point3& c = vertices_[face[2]];
        const auto t = intersect_triangle(ray, t_min, t_max, a, b, c);
        if (!t) {
            continue;
        }

        closest_hit.hit = true;
        closest_hit.t = *t;
        closest_hit.point = ray.at(*t);
        closest_hit.material_id = material_id_;
        closest_hit.set_face_normal(ray, face_normals_[i]);
        t_max = *t;
    }
    return closest_hit;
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
