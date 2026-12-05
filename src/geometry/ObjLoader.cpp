#include "geometry/ObjLoader.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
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

// The separators `operator>>` skipped in the old stream-based parser (isspace in
// the "C" locale, minus '\n', which ends the line). '\r' is one of them, so
// Windows line endings need no special case.
bool is_blank(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f';
}

// Splits one line into whitespace-separated tokens. The views point into the
// file buffer: nothing is copied.
class Tokens {
public:
    explicit Tokens(std::string_view line) noexcept : rest_(line) {}

    // Empty when the line has no more tokens.
    std::string_view next() noexcept {
        std::size_t begin = 0;
        while (begin < rest_.size() && is_blank(rest_[begin])) {
            ++begin;
        }
        std::size_t end = begin;
        while (end < rest_.size() && !is_blank(rest_[end])) {
            ++end;
        }
        const std::string_view token = rest_.substr(begin, end - begin);
        rest_.remove_prefix(end);
        return token;
    }

private:
    std::string_view rest_;
};

// Accepts exactly what std::stoll accepted for a whole token: an optional sign
// and decimal digits, in range. from_chars does not accept '+', so skip it here.
long long parse_integer(std::string_view text,
                        const std::filesystem::path& path,
                        std::size_t line_number) {
    if (text.empty()) {
        parse_error(path, line_number, "empty face index");
    }
    const char* first = text.data();
    const char* const last = text.data() + text.size();
    if (*first == '+') {
        ++first;
        // "+-1" must stay invalid, as it was for stoll.
        if (first == last || *first < '0' || *first > '9') {
            parse_error(path, line_number, "invalid face index '" + std::string(text) + "'");
        }
    }
    long long value = 0;
    const auto [end, error] = std::from_chars(first, last, value);
    if (error != std::errc{} || end != last || value == 0) {
        parse_error(path, line_number, "invalid face index '" + std::string(text) + "'");
    }
    return value;
}

// std::stod is strtod plus two checks, repeated here: ERANGE (overflow or
// underflow) and "nothing parsed" are errors. Using strtod itself keeps every
// parsed value bit-identical to the old parser. (from_chars for double would
// avoid errno, but this SDK only ships it from macOS 26.)
//
// strtod needs a terminated string. The token lies inside the file buffer,
// which std::string terminates with '\0', and it is followed by a blank, '#',
// '\n' or that '\0', none of which can continue a number. So strtod stops at
// the token's end or earlier, and `end` tells which.
double parse_coordinate(std::string_view text,
                        const std::filesystem::path& path,
                        std::size_t line_number) {
    char* end = nullptr;
    const int saved_errno = errno;
    errno = 0;
    const double value = std::strtod(text.data(), &end);
    const int parse_errno = errno;
    errno = saved_errno;
    if (parse_errno == ERANGE || end != text.data() + text.size()) {
        parse_error(path, line_number,
                    "invalid vertex coordinate '" + std::string(text) + "'");
    }
    return value;
}

std::size_t resolve_index(std::string_view text, std::size_t count,
                          const std::filesystem::path& path,
                          std::size_t line_number) {
    const long long raw = parse_integer(text, path, line_number);
    const auto signed_count = static_cast<long long>(count);
    const long long zero_based = raw > 0 ? raw - 1 : signed_count + raw;
    if (zero_based < 0 || zero_based >= signed_count) {
        parse_error(path, line_number, "face index '" + std::string(text) +
                    "' is out of range");
    }
    return static_cast<std::size_t>(zero_based);
}

// v, v/vt, v//vn or v/vt/vn. Texture and normal indices are only
// range-checked: the mesh keeps positions only.
std::size_t parse_face_vertex(std::string_view token,
                              std::size_t vertex_count,
                              std::size_t texcoord_count,
                              std::size_t normal_count,
                              const std::filesystem::path& path,
                              std::size_t line_number) {
    const std::size_t first_slash = token.find('/');
    if (first_slash == std::string_view::npos) {
        return resolve_index(token, vertex_count, path, line_number);
    }

    const std::string_view position = token.substr(0, first_slash);
    const std::size_t second_slash = token.find('/', first_slash + 1);
    if (second_slash == std::string_view::npos) {
        const std::string_view texcoord = token.substr(first_slash + 1);
        if (texcoord.empty()) {
            parse_error(path, line_number, "malformed face vertex '" + std::string(token) + "'");
        }
        static_cast<void>(resolve_index(texcoord, texcoord_count, path, line_number));
    } else {
        if (token.find('/', second_slash + 1) != std::string_view::npos) {
            parse_error(path, line_number, "malformed face vertex '" + std::string(token) + "'");
        }
        const std::string_view texcoord = token.substr(
            first_slash + 1, second_slash - first_slash - 1);
        const std::string_view normal = token.substr(second_slash + 1);
        if (normal.empty()) {
            parse_error(path, line_number, "malformed face vertex '" + std::string(token) + "'");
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
        return;  // Scene::add_mesh performs the exact degeneracy check.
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

// The whole file in one buffer: one allocation and one read, instead of a
// string and a stream per line.
std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open OBJ file: " + path.string());
    }
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    if (size < 0) {
        throw std::runtime_error("error while reading OBJ file: " + path.string());
    }
    std::string contents(static_cast<std::size_t>(size), '\0');
    input.seekg(0, std::ios::beg);
    input.read(contents.data(), size);
    if (!input) {
        throw std::runtime_error("error while reading OBJ file: " + path.string());
    }
    return contents;
}

}  // namespace

Mesh load_obj(const std::filesystem::path& path) {
    const std::string contents = read_file(path);

    std::vector<Point3> vertices;
    std::vector<Mesh::Face> faces;
    std::size_t texcoord_count = 0;
    std::size_t normal_count = 0;
    // Reused for every face, so its capacity is allocated once.
    std::vector<std::size_t> polygon;

    std::string_view rest{contents};
    std::size_t line_number = 0;
    while (!rest.empty()) {
        ++line_number;
        const std::size_t newline = rest.find('\n');
        std::string_view line = rest.substr(0, newline);
        rest.remove_prefix(newline == std::string_view::npos ? rest.size() : newline + 1);

        const std::size_t comment = line.find('#');
        if (comment != std::string_view::npos) {
            line = line.substr(0, comment);
        }
        Tokens tokens{line};
        const std::string_view kind = tokens.next();
        if (kind.empty()) {
            continue;
        }

        if (kind == "v") {
            // All tokens are parsed, so a bad fifth coordinate is reported as
            // invalid rather than as a wrong count.
            std::array<double, 4> values{};
            std::size_t value_count = 0;
            for (std::string_view token = tokens.next(); !token.empty(); token = tokens.next()) {
                const double value = parse_coordinate(token, path, line_number);
                if (value_count < values.size()) {
                    values[value_count] = value;
                }
                ++value_count;
            }
            if (value_count != 3 && value_count != 4) {
                parse_error(path, line_number,
                            "vertex must contain three coordinates and optional w");
            }
            if (!std::isfinite(values[0]) || !std::isfinite(values[1]) ||
                !std::isfinite(values[2]) ||
                (value_count == 4 && (!std::isfinite(values[3]) || values[3] == 0.0))) {
                parse_error(path, line_number, "vertex coordinates must be finite and w nonzero");
            }
            const double divisor = value_count == 4 ? values[3] : 1.0;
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
            polygon.clear();
            for (std::string_view token = tokens.next(); !token.empty(); token = tokens.next()) {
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
    return Mesh{.vertices = std::move(vertices), .faces = std::move(faces)};
}

}  // namespace pathtracer
