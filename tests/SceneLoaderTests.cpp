#include <cassert>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <variant>

#include "geometry/Sphere.h"
#include "geometry/Triangle.h"
#include "geometry/TriangleTransform.h"
#include "materials/Dielectric.h"
#include "materials/Emission.h"
#include "materials/Lambertian.h"
#include "materials/Metal.h"
#include "rendering/RenderConfig.h"
#include "scene/SceneLoader.h"

namespace {

class TempScene {
public:
    TempScene() : directory_(create_directory()), path_(directory_ / "scene.json") {}
    ~TempScene() {
        std::error_code error;
        std::filesystem::remove_all(directory_, error);
    }

    const std::filesystem::path& path() const { return path_; }
    void write(const std::string& contents) const {
        std::ofstream output(path_);
        output << contents;
        if (!output) throw std::runtime_error("failed to write test scene");
    }
    void write_obj() const {
        std::ofstream output(directory_ / "relative.obj");
        output << "v -1 -1 -2\nv 1 -1 -2\nv 0 1 -2\nf 1 2 3\n";
        if (!output) throw std::runtime_error("failed to write test OBJ");
    }

private:
    static std::filesystem::path create_directory() {
        static std::atomic<unsigned long long> sequence{0};
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 100; ++attempt) {
            const auto directory = base / ("pathtracer_scene_" + std::to_string(timestamp) +
                                            "_" + std::to_string(sequence++));
            std::error_code error;
            if (std::filesystem::create_directory(directory, error)) return directory;
            if (error) throw std::runtime_error("failed to create test directory");
        }
        throw std::runtime_error("could not create unique test directory");
    }

    std::filesystem::path directory_;
    std::filesystem::path path_;
};

template <typename Exception, typename Callable>
void assert_throws(Callable&& callable) {
    bool threw = false;
    try { callable(); } catch (const Exception&) { threw = true; }
    assert(threw);
}

const std::string valid_scene = R"json({
  "camera":{"position":[0,0,0],"target":[0,0,-1],"up":[0,1,0],"vertical_fov_degrees":60},
  "materials":{
    "diffuse":{"type":"lambertian","albedo":[0.8,0.4,0.2]},
    "metal":{"type":"metal","reflectance":[0.9,0.9,0.9]},
    "glass":{"type":"dielectric","index_of_refraction":1.5},
    "light":{"type":"emission","radiance":[6,0,2]}
  },
  "objects":[
    {"type":"sphere","center":[0,0,-2],"radius":0.5,"material":"diffuse"},
    {"type":"triangle","a":[-1,-1,-3],"b":[1,-1,-3],"c":[0,1,-3],"material":"metal"},
    {"type":"mesh","vertices":[[-1,-1,-4],[1,-1,-4],[0,1,-4]],"faces":[[0,1,2]],"material":"glass"},
    {"type":"obj","path":"relative.obj","material":"diffuse"}
  ]
})json";

// The valid scene has one object of each type; all but the sphere are a
// single triangle. Object 0 is the sphere, objects 1-3 are triangles 0-2.
pathtracer::HitRecord object_hit(const pathtracer::Scene& scene, std::size_t object,
                                 const pathtracer::Ray& ray) {
    if (object == 0) {
        const pathtracer::Sphere& sphere = scene.spheres()[0];
        const double t = pathtracer::intersect_sphere(sphere, ray, 0.001, 100);
        return t == pathtracer::no_hit ? pathtracer::HitRecord{}
                                       : pathtracer::sphere_hit_record(sphere, ray, t);
    }
    const pathtracer::Triangle& triangle = scene.triangles()[object - 1];
    const double t = pathtracer::intersect_triangle(
        pathtracer::make_triangle_transform(triangle), ray, 0.001, 100);
    return t == pathtracer::no_hit ? pathtracer::HitRecord{}
                                   : pathtracer::triangle_hit_record(triangle, ray, t);
}

}  // namespace

int main() {
    using namespace pathtracer;
    TempScene file;
    file.write_obj();
    file.write(valid_scene);

    LoadedScene loaded = load_scene(file.path());
    assert(loaded.scene.object_count() == 4);
    assert(loaded.scene.spheres().size() == 1 && loaded.scene.triangles().size() == 3);
    assert(loaded.camera.camera_position == Point3(0, 0, 0));
    assert(loaded.camera.camera_target == Point3(0, 0, -1));
    assert(loaded.camera.vertical_fov_degrees == 60);
    assert(std::holds_alternative<Lambertian>(loaded.scene.material(0)));
    assert(std::holds_alternative<Metal>(loaded.scene.material(1)));
    assert(std::holds_alternative<Dielectric>(loaded.scene.material(2)));
    assert(std::get<Emission>(loaded.scene.material(3)).radiance == Color(6, 0, 2));
    assert(std::get<Lambertian>(loaded.scene.material(
        loaded.scene.spheres()[0].material_id)).albedo == Color(0.8, 0.4, 0.2));

    // Each object gets its own offset. Compare intersections against the
    // original geometry with a correspondingly translated ray.
    const std::string types[] = {"sphere", "triangle", "mesh", "obj"};
    const Vec3 offsets[] = {{3, -2, 1}, {-4, 3, -2}, {2, 4, -3}, {-3, -4, 2}};
    std::string positioned_scene = valid_scene;
    for (std::size_t i = 0; i < 4; ++i) {
        const std::string marker = "\"type\":\"" + types[i] + "\"";
        const std::string position = ",\"position\":[" + std::to_string(offsets[i].x()) +
            "," + std::to_string(offsets[i].y()) + "," + std::to_string(offsets[i].z()) + "]";
        positioned_scene.insert(positioned_scene.find(marker) + marker.size(), position);
    }
    file.write(positioned_scene);
    const LoadedScene positioned = load_scene(file.path());
    for (std::size_t i = 0; i < 4; ++i) {
        const auto before = object_hit(loaded.scene, i, Ray{{0, 0, 0}, {0, 0, -1}});
        const auto after = object_hit(positioned.scene, i, Ray{offsets[i], {0, 0, -1}});
        assert(before.hit && after.hit);
        assert(std::abs(before.t - after.t) < 1e-12);
        assert(after.point == before.point + offsets[i]);
        assert(after.normal == before.normal);
        assert(after.material_id == before.material_id);
        assert(after.front_face == before.front_face);
        assert(!object_hit(positioned.scene, i, Ray{{0, 0, 0}, {0, 0, -1}}).hit);
    }
    // Mesh and OBJ vertices are translated exactly.
    for (std::size_t i = 1; i < 3; ++i) {
        const Triangle& before = loaded.scene.triangles()[i];
        const Triangle& after = positioned.scene.triangles()[i];
        assert(after.a == before.a + offsets[i + 1]);
        assert(after.b == before.b + offsets[i + 1]);
        assert(after.c == before.c + offsets[i + 1]);
    }

    // Explicit zero offsets must agree with omitted positions.
    std::string zero_scene = valid_scene;
    for (const auto& type : types) {
        const std::string marker = "\"type\":\"" + type + "\"";
        zero_scene.insert(zero_scene.find(marker) + marker.size(), ",\"position\":[0,0,0]");
    }
    file.write(zero_scene);
    const LoadedScene zero = load_scene(file.path());
    for (std::size_t i = 0; i < 4; ++i) {
        const Ray ray{{0, 0, 0}, {0, 0, -1}};
        const auto before = object_hit(loaded.scene, i, ray);
        const auto after = object_hit(zero.scene, i, ray);
        assert(after.hit && after.t == before.t && after.point == before.point);
    }

    // The same OBJ twice, spelled differently: it is parsed once, but each
    // object still gets its own position and material, and the first object's
    // offset does not leak into the second (the cache holds the untranslated mesh).
    file.write(R"json({
      "camera":{"position":[0,0,0],"target":[0,0,-1],"up":[0,1,0],"vertical_fov_degrees":60},
      "materials":{
        "diffuse":{"type":"lambertian","albedo":[0.8,0.4,0.2]},
        "metal":{"type":"metal","reflectance":[0.9,0.9,0.9]}
      },
      "objects":[
        {"type":"obj","path":"relative.obj","material":"diffuse","position":[3,0,0]},
        {"type":"obj","path":"./relative.obj","material":"metal"},
        {"type":"obj","path":"relative.obj","material":"metal","position":[0,-5,0]}
      ]
    })json");
    const LoadedScene reused = load_scene(file.path());
    assert(reused.scene.triangles().size() == 3);
    const Triangle& original = loaded.scene.triangles()[2];  // relative.obj, no offset
    const Vec3 reuse_offsets[] = {{3, 0, 0}, {0, 0, 0}, {0, -5, 0}};
    for (std::size_t i = 0; i < 3; ++i) {
        const Triangle& copy = reused.scene.triangles()[i];
        assert(copy.a == original.a + reuse_offsets[i]);
        assert(copy.b == original.b + reuse_offsets[i]);
        assert(copy.c == original.c + reuse_offsets[i]);
    }
    assert(reused.scene.triangles()[0].material_id == 0);
    assert(reused.scene.triangles()[1].material_id == 1);
    assert(reused.scene.triangles()[2].material_id == 1);

    // Keep the OBJ available so an unrelated missing-file error cannot make an
    // invalid-field test pass accidentally. Check the diagnostic as well.
    const auto rejects = [&](const std::string& from, const std::string& to,
                             const std::string& message) {
        std::string contents = valid_scene;
        const auto position = contents.find(from);
        assert(position != std::string::npos);
        contents.replace(position, from.size(), to);
        file.write(contents);
        bool rejected = false;
        try {
            static_cast<void>(load_scene(file.path()));
        } catch (const std::invalid_argument& error) {
            rejected = true;
            assert(std::string(error.what()).find(message) != std::string::npos);
        }
        assert(rejected);
    };
    rejects("\"target\":[0,0,-1]", "\"target\":[0,0,0]", "camera is invalid");
    rejects("\"radius\":0.5", "\"radius\":0", "radius");
    rejects("[0.8,0.4,0.2]", "[1.8,0.4,0.2]", "albedo");
    rejects("\"index_of_refraction\":1.5", "\"index_of_refraction\":0", "positive");
    for (const std::string value : {"[-1,0,2]", "[6,-1,2]", "[6,0,-1]",
                                   "[6,2]", "[6,0,2,1]", "[6,0,\"2\"]", "null"}) {
        rejects("[6,0,2]", value, "radiance");
    }
    rejects("\"radiance\":[6,0,2]", "\"other\":[6,0,2]", "radiance");
    for (const std::string index : {"-1", "1.5", "18446744073709551616", "3"}) {
        rejects("\"faces\":[[0,1,2]]", "\"faces\":[[0,1," + index + "]]", "objects[2]");
    }
    rejects("relative.obj", "missing.obj", "objects[3]");
    for (std::size_t i = 0; i < 4; ++i) {
        const std::string marker = "\"type\":\"" + types[i] + "\"";
        for (const std::string value : {"null", "5", "[]", "[1,2]", "[1,2,3,4]", "[1,\"2\",3]"}) {
            rejects(marker, marker + ",\"position\":" + value,
                    "objects[" + std::to_string(i) + "].position");
        }
    }
    assert_throws<std::runtime_error>([&] {
        static_cast<void>(load_scene(file.path().parent_path() / "missing.json"));
    });

    TempScene invalid;
    invalid.write("{ this is not valid JSON }");
    assert_throws<std::runtime_error>([&] { static_cast<void>(load_scene(invalid.path())); });

    std::string unknown_material = valid_scene;
    const auto material_name = unknown_material.find("\"material\":\"diffuse\"");
    unknown_material.replace(material_name, std::string("\"material\":\"diffuse\"").size(),
                             "\"material\":\"missing\"");
    invalid.write(unknown_material);
    assert_throws<std::invalid_argument>([&] { static_cast<void>(load_scene(invalid.path())); });

    std::string wrong_type = valid_scene;
    const auto first_number = wrong_type.find("\"vertical_fov_degrees\":60");
    wrong_type.replace(first_number, std::string("\"vertical_fov_degrees\":60").size(),
                       "\"vertical_fov_degrees\":\"60\"");
    invalid.write(wrong_type);
    assert_throws<std::invalid_argument>([&] { static_cast<void>(load_scene(invalid.path())); });

    char program[] = "pathtracer";
    char option[] = "--scene";
    char scene_path[] = "custom.json";
    char* arguments[] = {program, option, scene_path};
    assert(parse_arguments(3, arguments).scene_path == "custom.json");
    assert(!parse_arguments(3, arguments).quiet);
    assert(parse_arguments(3, arguments).stats_json_path.empty());

    char quiet[] = "--quiet";
    char stats_option[] = "--stats-json";
    char stats_path[] = "stats.json";
    char* benchmark_arguments[] = {program, quiet, stats_option, stats_path};
    const ParsedArguments benchmark = parse_arguments(4, benchmark_arguments);
    assert(benchmark.quiet);
    assert(benchmark.stats_json_path == "stats.json");
    assert(benchmark.config.backend == pathtracer::Backend::cpu);

    char backend_option[] = "--backend";
    char cuda[] = "cuda";
    char* backend_arguments[] = {program, backend_option, cuda};
    assert(parse_arguments(3, backend_arguments).config.backend == pathtracer::Backend::cuda);
    assert(pathtracer::backend_available(pathtracer::Backend::cpu));
#ifdef PATHTRACER_HAS_CUDA
    assert(pathtracer::backend_available(pathtracer::Backend::cuda));
#else
    assert(!pathtracer::backend_available(pathtracer::Backend::cuda));
#endif

    char gpu_batch_option[] = "--gpu-batch";
    char eight[] = "8";
    char* gpu_batch_arguments[] = {program, gpu_batch_option, eight};
    assert(parse_arguments(3, gpu_batch_arguments).config.gpu_samples_per_launch == 8);
    char zero_batch[] = "0";
    char* bad_gpu_batch_arguments[] = {program, gpu_batch_option, zero_batch};
    assert_throws<std::invalid_argument>(
        [&] { static_cast<void>(parse_arguments(3, bad_gpu_batch_arguments)); });

    char gpu_block_option[] = "--gpu-block";
    char block_32x4[] = "32x4";
    char* block_2d_arguments[] = {program, gpu_block_option, block_32x4};
    const auto block_2d = parse_arguments(3, block_2d_arguments).config;
    assert(block_2d.gpu_block_x == 32 && block_2d.gpu_block_y == 4 && !block_2d.gpu_block_linear);
    assert(pathtracer::gpu_block_string(block_2d) == "32x4");
    char block_128[] = "128";
    char* block_linear_arguments[] = {program, gpu_block_option, block_128};
    const auto block_linear = parse_arguments(3, block_linear_arguments).config;
    assert(block_linear.gpu_block_x == 128 && block_linear.gpu_block_y == 1
           && block_linear.gpu_block_linear);
    assert(pathtracer::gpu_block_string(block_linear) == "128");
    assert(pathtracer::gpu_block_string(pathtracer::RenderConfig{}) == "8x16");
    for (const char* bad : {"64x32", "2048", "0x4", "16x", "x16", "16y16", ""}) {
        std::string bad_value = bad;
        char* bad_block_arguments[] = {program, gpu_block_option, bad_value.data()};
        assert_throws<std::invalid_argument>(
            [&] { static_cast<void>(parse_arguments(3, bad_block_arguments)); });
    }

    char gpu_schedule_option[] = "--gpu-schedule";
    char persistent[] = "persistent";
    char* schedule_arguments[] = {program, gpu_schedule_option, persistent};
    assert(parse_arguments(3, schedule_arguments).config.gpu_schedule
           == pathtracer::GpuSchedule::persistent);
    assert(pathtracer::RenderConfig{}.gpu_schedule == pathtracer::GpuSchedule::blocks);
    char bad_schedule[] = "dynamic";
    char* bad_schedule_arguments[] = {program, gpu_schedule_option, bad_schedule};
    assert_throws<std::invalid_argument>(
        [&] { static_cast<void>(parse_arguments(3, bad_schedule_arguments)); });

    char unknown_backend[] = "metal";
    char* bad_backend_arguments[] = {program, backend_option, unknown_backend};
    assert_throws<std::invalid_argument>(
        [&] { static_cast<void>(parse_arguments(3, bad_backend_arguments)); });
}
