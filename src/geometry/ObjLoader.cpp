#include "geometry/ObjLoader.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pathtracer {
namespace {

[[noreturn]] void parse_error(const std::filesystem::path& path,
                              std::size_t line_number,
                              const std::string& message) {
    throw std::invalid_argument(path.string() + ":" +
        std::to_string(line_number) + ": " + message);
}

long long parse_integer(const std::string& text,
                        const std::filesystem::path& path,
                        std::size_t line_number) {
    if (text.empty()) {
        parse_error(path, line_number, "empty face index");
    }
    std::size_t parsed = 0;
    long long value = 0;
    try {
        value = std::stoll(text, &parsed);
    } catch (const std::exception&) {
        parse_error(path, line_number, "invalid face index '" + text + "'");
    }
    if (parsed != text.size() || value == 0) {
        parse_error(path, line_number, "invalid face index '" + text + "'");
    }
    return value;
}

std::size_t resolve_index(const std::string& text, std::size_t count,
                          const std::filesystem::path& path,
                          std::size_t line_number) {
    const long long raw = parse_integer(text, path, line_number);
    const auto signed_count = static_cast<long long>(count);
    const long long zero_based = raw > 0 ? raw - 1 : signed_count + raw;
    if (zero_based < 0 || zero_based >= signed_count) {
        parse_error(path, line_number, "face index '" + text +
                    "' is out of range");
    }
    return static_cast<std::size_t>(zero_based);
}

std::size_t parse_face_vertex(const std::string& token,
                              std::size_t vertex_count,
                              std::size_t texcoord_count,
                              std::size_t normal_count,
                              const std::filesystem::path& path,
                              std::size_t line_number) {
    const std::size_t first_slash = token.find('/');
    if (first_slash == std::string::npos) {
        return resolve_index(token, vertex_count, path, line_number);
    }

    const std::string position = token.substr(0, first_slash);
    const std::size_t second_slash = token.find('/', first_slash + 1);
    if (second_slash == std::string::npos) {
        const std::string texcoord = token.substr(first_slash + 1);
        if (texcoord.empty()) {
            parse_error(path, line_number, "malformed face vertex '" + token + "'");
        }
        static_cast<void>(resolve_index(texcoord, texcoord_count, path, line_number));
    } else {
        if (token.find('/', second_slash + 1) != std::string::npos) {
            parse_error(path, line_number, "malformed face vertex '" + token + "'");
        }
        const std::string texcoord = token.substr(
            first_slash + 1, second_slash - first_slash - 1);
        const std::string normal = token.substr(second_slash + 1);
        if (normal.empty()) {
            parse_error(path, line_number, "malformed face vertex '" + token + "'");
        }
        if (!texcoord.empty()) {
            static_cast<void>(resolve_index(texcoord, texcoord_count, path, line_number));
        }
        static_cast<void>(resolve_index(normal, normal_count, path, line_number));
    }
    return resolve_index(position, vertex_count, path, line_number);
}

void validate_convex_planar_face(const std::vector<Point3>& vertices,
                                 const std::vector<std::size_t>& polygon,
                                 const std::filesystem::path& path,
                                 std::size_t line_number) {
    if (polygon.size() == 3) {
        return;  // TriangleMesh performs the exact degeneracy check.
    }

    Vec3 newell{};
    double scale = 0.0;
    const Point3& origin = vertices[polygon.front()];
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        const Point3& a = vertices[polygon[i]];
        const Point3& b = vertices[polygon[(i + 1) % polygon.size()]];
        newell += Vec3{
            (a.y() - b.y()) * (a.z() + b.z()),
            (a.z() - b.z()) * (a.x() + b.x()),
            (a.x() - b.x()) * (a.y() + b.y())};
        scale = std::max(scale, (a - origin).length());
    }
    if (scale == 0.0 || newell.length_squared() == 0.0 ||
        !std::isfinite(newell.length_squared())) {
        parse_error(path, line_number, "face polygon is degenerate");
    }
    const Vec3 normal = normalize(newell);
    const double plane_tolerance = 1e-8 * scale;
    for (const std::size_t index : polygon) {
        if (std::abs(dot(vertices[index] - origin, normal)) > plane_tolerance) {
            parse_error(path, line_number, "non-planar polygons are unsupported");
        }
    }

    constexpr double turn_tolerance = 1e-10;
    int winding = 0;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        const Point3& previous = vertices[polygon[i]];
        const Point3& current = vertices[polygon[(i + 1) % polygon.size()]];
        const Point3& next = vertices[polygon[(i + 2) % polygon.size()]];
        const double turn = dot(cross(current - previous, next - current), normal);
        if (std::abs(turn) <= turn_tolerance * scale * scale) {
            continue;
        }
        const int this_winding = turn > 0.0 ? 1 : -1;
        if (winding != 0 && winding != this_winding) {
            parse_error(path, line_number,
                        "concave polygons are unsupported (fan triangulation would be incorrect)");
        }
        winding = this_winding;
    }
    if (winding == 0) {
        parse_error(path, line_number, "face polygon is degenerate");
    }

    // Consistent local turns alone also admit some self-intersecting star
    // polygons. A convex polygon has every other vertex on the same side of
    // each directed edge, so verify that stronger condition explicitly.
    const double side_tolerance = turn_tolerance * scale * scale;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        const Point3& a = vertices[polygon[i]];
        const Point3& b = vertices[polygon[(i + 1) % polygon.size()]];
        for (std::size_t j = 0; j < polygon.size(); ++j) {
            if (j == i || j == (i + 1) % polygon.size()) {
                continue;
            }
            const double side = dot(cross(b - a, vertices[polygon[j]] - a), normal);
            if (winding * side < -side_tolerance) {
                parse_error(path, line_number,
                    "concave or self-intersecting polygons are unsupported");
            }
        }
    }
}

}  // namespace

TriangleMesh load_obj(const std::filesystem::path& path, MaterialId material_id) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open OBJ file: " + path.string());
    }

    std::vector<Point3> vertices;
    std::vector<TriangleMesh::Face> faces;
    std::size_t texcoord_count = 0;
    std::size_t normal_count = 0;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        std::istringstream record(line);
        std::string kind;
        if (!(record >> kind)) {
            continue;
        }

        if (kind == "v") {
            std::vector<double> values;
            std::string coordinate;
            while (record >> coordinate) {
                std::size_t parsed = 0;
                double value = 0.0;
                try {
                    value = std::stod(coordinate, &parsed);
                } catch (const std::exception&) {
                    parse_error(path, line_number,
                                "invalid vertex coordinate '" + coordinate + "'");
                }
                if (parsed != coordinate.size()) {
                    parse_error(path, line_number,
                                "invalid vertex coordinate '" + coordinate + "'");
                }
                values.push_back(value);
            }
            if (values.size() != 3 && values.size() != 4) {
                parse_error(path, line_number,
                            "vertex must contain three coordinates and optional w");
            }
            if (!std::isfinite(values[0]) || !std::isfinite(values[1]) ||
                !std::isfinite(values[2]) ||
                (values.size() == 4 && (!std::isfinite(values[3]) || values[3] == 0.0))) {
                parse_error(path, line_number, "vertex coordinates must be finite and w nonzero");
            }
            const double divisor = values.size() == 4 ? values[3] : 1.0;
            const Point3 point{values[0] / divisor, values[1] / divisor,
                               values[2] / divisor};
            if (!std::isfinite(point.x()) || !std::isfinite(point.y()) ||
                !std::isfinite(point.z())) {
                parse_error(path, line_number, "vertex coordinates are out of range");
            }
            vertices.push_back(point);
        } else if (kind == "vt") {
            ++texcoord_count;
        } else if (kind == "vn") {
            ++normal_count;
        } else if (kind == "f") {
            std::vector<std::size_t> polygon;
            std::string token;
            while (record >> token) {
                polygon.push_back(parse_face_vertex(token, vertices.size(),
                    texcoord_count, normal_count, path, line_number));
            }
            if (polygon.size() < 3) {
                parse_error(path, line_number, "face must contain at least three vertices");
            }
            validate_convex_planar_face(vertices, polygon, path, line_number);
            for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
                faces.push_back({polygon[0], polygon[i], polygon[i + 1]});
            }
        }
        // Other OBJ records (groups, objects, materials, smoothing, etc.) do
        // not affect this position-only, single-material mesh representation.
    }
    if (input.bad()) {
        throw std::runtime_error("error while reading OBJ file: " + path.string());
    }
    try {
        return TriangleMesh{std::move(vertices), std::move(faces), material_id};
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(path.string() + ": invalid mesh: " + error.what());
    }
}

}  // namespace pathtracer
