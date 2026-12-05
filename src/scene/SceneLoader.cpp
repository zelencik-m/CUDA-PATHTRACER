#include "scene/SceneLoader.h"

#include <boost/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "geometry/Mesh.h"
#include "geometry/ObjLoader.h"
#include "materials/Dielectric.h"
#include "materials/Emission.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"
#include "rendering/Camera.h"

namespace pathtracer {
namespace {

using Json = boost::json::value;
using Object = boost::json::object;
using Array = boost::json::array;

const Json& required(const Object& object, const char* key, const std::string& where) {
    const auto it = object.find(key);
    if (it == object.end()) {
        throw std::invalid_argument(where + " is missing required field '" + key + "'");
    }
    return it->value();
}

const Object& object_value(const Json& value, const std::string& where) {
    if (!value.is_object()) {
        throw std::invalid_argument(where + " must be an object");
    }
    return value.as_object();
}

const Array& array_value(const Json& value, const std::string& where) {
    if (!value.is_array()) {
        throw std::invalid_argument(where + " must be an array");
    }
    return value.as_array();
}

std::string string_value(const Json& value, const std::string& where) {
    if (!value.is_string()) {
        throw std::invalid_argument(where + " must be a string");
    }
    return boost::json::value_to<std::string>(value);
}

double number_value(const Json& value, const std::string& where) {
    if (!value.is_number()) {
        throw std::invalid_argument(where + " must be a number");
    }
    const double result = value.to_number<double>();
    if (!std::isfinite(result)) {
        throw std::invalid_argument(where + " must be a finite number");
    }
    return result;
}

Vec3 vector_value(const Json& value, const std::string& where) {
    const Array& components = array_value(value, where);
    if (components.size() != 3) {
        throw std::invalid_argument(where + " must contain exactly three numbers");
    }
    return {number_value(components[0], where), number_value(components[1], where),
            number_value(components[2], where)};
}

Material material_value(const Json& value, const std::string& where) {
    const Object& object = object_value(value, where);
    const std::string type = string_value(required(object, "type", where), where + ".type");
    if (type == "lambertian") {
        const Color albedo = vector_value(required(object, "albedo", where), where + ".albedo");
        if (albedo.x() < 0.0 || albedo.x() > 1.0 || albedo.y() < 0.0 || albedo.y() > 1.0 ||
            albedo.z() < 0.0 || albedo.z() > 1.0) {
            throw std::invalid_argument(where + ".albedo channels must be in [0, 1]");
        }
        return Lambertian{albedo};
    }
    if (type == "metal") {
        const Color reflectance = vector_value(
            required(object, "reflectance", where), where + ".reflectance");
        if (reflectance.x() < 0.0 || reflectance.x() > 1.0 || reflectance.y() < 0.0 ||
            reflectance.y() > 1.0 || reflectance.z() < 0.0 || reflectance.z() > 1.0) {
            throw std::invalid_argument(where + ".reflectance channels must be in [0, 1]");
        }
        return Metal{reflectance};
    }
    if (type == "emission") {
        const Color radiance = vector_value(
            required(object, "radiance", where), where + ".radiance");
        if (radiance.x() < 0.0 || radiance.y() < 0.0 || radiance.z() < 0.0) {
            throw std::invalid_argument(where + ".radiance channels must be non-negative");
        }
        return Emission{radiance};
    }
    if (type == "dielectric") {
        const double ior = number_value(required(object, "index_of_refraction", where),
                                        where + ".index_of_refraction");
        if (ior <= 0.0) {
            throw std::invalid_argument(where + ".index_of_refraction must be positive");
        }
        return Dielectric{ior};
    }
    throw std::invalid_argument(where + ".type has unknown material type '" + type + "'");
}

MaterialId material_id(const Object& object, const std::map<std::string, MaterialId>& materials,
                       const std::string& where) {
    const std::string name = string_value(required(object, "material", where), where + ".material");
    const auto found = materials.find(name);
    if (found == materials.end()) {
        throw std::invalid_argument(where + " references unknown material '" + name + "'");
    }
    return found->second;
}

std::vector<Point3> vertices_value(const Json& value, const std::string& where) {
    std::vector<Point3> vertices;
    for (const Json& vertex : array_value(value, where)) {
        vertices.push_back(vector_value(vertex, where + " vertex"));
    }
    return vertices;
}

std::vector<Mesh::Face> faces_value(const Json& value, const std::string& where) {
    std::vector<Mesh::Face> faces;
    for (const Json& vertex_indices : array_value(value, where)) {
        const Array& indices = array_value(vertex_indices, where + " face");
        if (indices.size() != 3) {
            throw std::invalid_argument(where + " faces must contain exactly three indices");
        }
        Mesh::Face face{};
        for (std::size_t i = 0; i < face.size(); ++i) {
            const Json& raw = indices[i];
            if (!raw.is_uint64() && (!raw.is_int64() || raw.as_int64() < 0)) {
                throw std::invalid_argument(where + " face indices must be non-negative integers");
            }
            const std::uint64_t index = raw.is_uint64()
                                            ? raw.as_uint64()
                                            : static_cast<std::uint64_t>(raw.as_int64());
            if (index > std::numeric_limits<std::size_t>::max()) {
                throw std::invalid_argument(where + " face index exceeds the platform limit");
            }
            face[i] = static_cast<std::size_t>(index);
        }
        faces.push_back(face);
    }
    return faces;
}

}  // namespace

LoadedScene load_scene(const std::filesystem::path& path) {
    Json root;
    try {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("file could not be opened");
        }
        std::string contents{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
        if (input.bad()) {
            throw std::runtime_error("read failed");
        }
        root = boost::json::parse(contents);
    } catch (const std::exception& error) {
        throw std::runtime_error("could not read scene '" + path.string() + "': " + error.what());
    }
    const Object& root_object = object_value(root, "scene");

    LoadedScene loaded;
    const Object& camera = object_value(required(root_object, "camera", "scene"), "camera");
    loaded.camera.camera_position = vector_value(required(camera, "position", "camera"), "camera.position");
    loaded.camera.camera_target = vector_value(required(camera, "target", "camera"), "camera.target");
    loaded.camera.camera_up = vector_value(required(camera, "up", "camera"), "camera.up");
    loaded.camera.vertical_fov_degrees = number_value(
        required(camera, "vertical_fov_degrees", "camera"), "camera.vertical_fov_degrees");
    try {
        const Camera validated_camera{1, 1, loaded.camera.vertical_fov_degrees,
                                      loaded.camera.camera_position, loaded.camera.camera_target,
                                      loaded.camera.camera_up};
        (void)validated_camera;
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("camera is invalid: ") + error.what());
    }

    std::map<std::string, MaterialId> materials;
    const Object& material_definitions = object_value(
        required(root_object, "materials", "scene"), "scene.materials");
    for (const auto& named_material : material_definitions) {
        const std::string name = named_material.key();
        const auto id = loaded.scene.add_material(
            material_value(named_material.value(), "materials." + name));
        materials.emplace(name, id);
    }

    const Array& objects = array_value(required(root_object, "objects", "scene"), "scene.objects");
    const std::filesystem::path scene_directory = std::filesystem::absolute(path).parent_path();
    // Each OBJ file is parsed once per scene, untranslated; objects that reuse
    // it (e.g. the same mesh with two materials) copy the parsed mesh.
    std::map<std::filesystem::path, Mesh> obj_cache;
    for (std::size_t i = 0; i < objects.size(); ++i) {
        const std::string where = "objects[" + std::to_string(i) + "]";
        const Object& object = object_value(objects[i], where);
        const std::string type = string_value(required(object, "type", where), where + ".type");
        const MaterialId id = material_id(object, materials, where);
        const auto position_field = object.find("position");
        const Vec3 position = position_field == object.end()
                                  ? Vec3{0, 0, 0}
                                  : vector_value(position_field->value(), where + ".position");
        try {
            if (type == "sphere") {
                loaded.scene.add_sphere(
                    vector_value(required(object, "center", where), where + ".center") + position,
                    number_value(required(object, "radius", where), where + ".radius"), id);
            } else if (type == "triangle") {
                loaded.scene.add_triangle(
                    vector_value(required(object, "a", where), where + ".a") + position,
                    vector_value(required(object, "b", where), where + ".b") + position,
                    vector_value(required(object, "c", where), where + ".c") + position, id);
            } else if (type == "mesh") {
                Mesh mesh{
                    .vertices = vertices_value(required(object, "vertices", where), where + ".vertices"),
                    .faces = faces_value(required(object, "faces", where), where + ".faces")};
                for (Point3& vertex : mesh.vertices) vertex += position;
                loaded.scene.add_mesh(mesh, id);
            } else if (type == "obj") {
                std::filesystem::path obj_path{
                    string_value(required(object, "path", where), where + ".path")};
                if (obj_path.is_relative()) {
                    obj_path = scene_directory / obj_path;
                }
                // "./b.obj" and "b.obj" are the same file: the key is the
                // canonical path (absolute, no "." or "..", symlinks resolved).
                // canonical() fails if the file does not exist; then load_obj
                // runs uncached and reports the error as before.
                std::error_code canonical_error;
                std::filesystem::path key =
                    std::filesystem::canonical(obj_path, canonical_error);
                auto cached = obj_cache.end();
                if (!canonical_error) {
                    cached = obj_cache.find(key);
                    if (cached == obj_cache.end()) {
                        cached = obj_cache.emplace(std::move(key), load_obj(obj_path)).first;
                    }
                }
                Mesh mesh = canonical_error ? load_obj(obj_path) : cached->second;
                // Skipped at zero: -0.0 + 0.0 would turn -0.0 coordinates into +0.0.
                if (position != Vec3{0, 0, 0}) {
                    for (Point3& vertex : mesh.vertices) vertex += position;
                }
                try {
                    loaded.scene.add_mesh(mesh, id);
                } catch (const std::invalid_argument& error) {
                    throw std::invalid_argument(obj_path.string() + ": invalid mesh: " + error.what());
                }
            } else {
                throw std::invalid_argument("unknown object type '" + type + "'");
            }
        } catch (const std::exception& error) {
            throw std::invalid_argument(where + ": " + error.what());
        }
    }
    return loaded;
}

}  // namespace pathtracer
