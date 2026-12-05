#include <cassert>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "geometry/ObjLoader.h"
#include "scene/Scene.h"

namespace {

class TempObj {
public:
    explicit TempObj(const std::string& name)
        : directory_(create_unique_directory()), path_(directory_ / name) {}
    ~TempObj() {
        std::error_code error;
        std::filesystem::remove_all(directory_, error);
    }

    const std::filesystem::path& path() const { return path_; }
    void write(const std::string& contents) const {
        std::ofstream output(path_);
        output << contents;
        if (!output) {
            throw std::runtime_error("failed to write test OBJ");
        }
    }

private:
    static std::filesystem::path create_unique_directory() {
        static std::atomic<unsigned long long> sequence{0};
        const auto timestamp = std::chrono::steady_clock::now()
                                   .time_since_epoch().count();
        const std::filesystem::path base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 100; ++attempt) {
            const auto suffix = sequence.fetch_add(1, std::memory_order_relaxed);
            const auto directory = base / ("cuda_pathtracer_obj_test_" +
                std::to_string(timestamp) + "_" + std::to_string(suffix));
            std::error_code error;
            if (std::filesystem::create_directory(directory, error)) {
                return directory;
            }
            if (error) {
                throw std::runtime_error("failed to create OBJ test directory: " +
                                         error.message());
            }
        }
        throw std::runtime_error("could not allocate unique OBJ test directory");
    }

    std::filesystem::path directory_;
    std::filesystem::path path_;
};

template <typename Exception, typename Callable>
void assert_throws(Callable&& callable) {
    bool threw = false;
    try {
        callable();
    } catch (const Exception&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    using namespace pathtracer;
    Scene scene;
    const MaterialId material = scene.add_material(Lambertian{Color{0.5, 0.5, 0.5}});
    const double infinity = std::numeric_limits<double>::infinity();

    // Positive indices, slash forms, comments, ignored scene records, and a
    // convex quad exercise the supported OBJ-to-indexed-mesh conversion.
    TempObj valid{"cuda_pathtracer_obj_loader_valid.obj"};
    valid.write(
        "# square in the z=-2 plane\n"
        "v -1 -1 -2\n"
        "v 1 -1 -2\n"
        "v 1 1 -2\n"
        "v -1 1 -2\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "vn 0 0 1\n"
        "o square\nusemtl ignored\ns off\n"
        "f 1/1/1 2/2/1 3/3/1 4/4/1 # quad\n");
    const Mesh quad = load_obj(valid.path());
    assert(quad.vertices.size() == 4);
    assert(quad.faces.size() == 2);
    assert((quad.faces[0] == Mesh::Face{0, 1, 2}));
    assert((quad.faces[1] == Mesh::Face{0, 2, 3}));
    scene.add_mesh(quad, material);
    const HitRecord quad_hit = scene.intersect(
        Ray{Point3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}}, 0.0, infinity);
    assert(quad_hit.hit && quad_hit.t == 2.0);
    assert(quad_hit.material_id == material);
    assert((quad_hit.normal == Vec3{0.0, 0.0, 1.0}));

    // Negative indices are relative to the vertex list at the face; both
    // v//vn and v/vt spellings are accepted.
    TempObj negative{"cuda_pathtracer_obj_loader_negative.obj"};
    negative.write(
        "v -1 -1 -3\nv 1 -1 -3\nv 0 1 -3\n"
        "vt 0 0\nvn 0 0 1\n"
        "f -3//1 -2/1 -1//1\n");
    const Mesh triangle = load_obj(negative.path());
    assert(triangle.vertices.size() == 3 && triangle.faces.size() == 1);
    Scene triangle_scene;
    triangle_scene.add_mesh(triangle, triangle_scene.add_material(Lambertian{Color{}}));
    const HitRecord triangle_hit = triangle_scene.intersect(
        Ray{Point3{}, Vec3{0.0, 0.0, -1.0}}, 0.0, infinity);
    assert(triangle_hit.hit && triangle_hit.t == 3.0);

    TempObj malformed{"cuda_pathtracer_obj_loader_malformed.obj"};
    malformed.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1// 2 3\n");
    assert_throws<std::invalid_argument>([&] {
        static_cast<void>(load_obj(malformed.path()));
    });

    TempObj bad_index{"cuda_pathtracer_obj_loader_bad_index.obj"};
    bad_index.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n");
    assert_throws<std::invalid_argument>([&] {
        static_cast<void>(load_obj(bad_index.path()));
    });

    for (const std::string& index : {"0", "-4"}) {
        TempObj invalid_index{"bad_index.obj"};
        invalid_index.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf " +
                            index + " 2 3\n");
        assert_throws<std::invalid_argument>([&] {
            static_cast<void>(load_obj(invalid_index.path()));
        });
    }

    TempObj bad_vertex{"cuda_pathtracer_obj_loader_bad_vertex.obj"};
    bad_vertex.write("v 0 nope 0\n");
    assert_throws<std::invalid_argument>([&] {
        static_cast<void>(load_obj(bad_vertex.path()));
    });

    for (const std::string& optional_coordinate : {"1e", "1e999"}) {
        TempObj malformed_vertex{"malformed_vertex.obj"};
        malformed_vertex.write("v 0 0 0 " + optional_coordinate + "\n");
        assert_throws<std::invalid_argument>([&] {
            static_cast<void>(load_obj(malformed_vertex.path()));
        });
    }

    // A degenerate triangle parses; the scene rejects it.
    TempObj degenerate{"degenerate_triangle.obj"};
    degenerate.write("v 0 0 0\nv 1 1 1\nv 2 2 2\nf 1 2 3\n");
    const Mesh degenerate_mesh = load_obj(degenerate.path());
    assert(degenerate_mesh.faces.size() == 1);
    assert_throws<std::invalid_argument>([&] { scene.add_mesh(degenerate_mesh, material); });

    TempObj concave{"cuda_pathtracer_obj_loader_concave.obj"};
    concave.write(
        "v 0 0 0\nv 2 0 0\nv 1 0.5 0\nv 2 2 0\nv 0 2 0\n"
        "f 1 2 3 4 5\n");
    assert_throws<std::invalid_argument>([&] {
        static_cast<void>(load_obj(concave.path()));
    });

    TempObj star{"cuda_pathtracer_obj_loader_star.obj"};
    star.write(
        "v 0 1 0\nv 0.951 0.309 0\nv 0.588 -0.809 0\n"
        "v -0.588 -0.809 0\nv -0.951 0.309 0\n"
        "f 1 3 5 2 4\n");
    assert_throws<std::invalid_argument>([&] {
        static_cast<void>(load_obj(star.path()));
    });

    TempObj non_planar{"non_planar.obj"};
    non_planar.write(
        "v 0 0 0\nv 1 0 0\nv 1 1 0.1\nv 0 1 0\nf 1 2 3 4\n");
    assert_throws<std::invalid_argument>([&] {
        static_cast<void>(load_obj(non_planar.path()));
    });

    // Whitespace and layout the old stream-based parser accepted: tabs, CRLF line
    // endings, a comment glued to a number, '+' signs (std::stod/std::stoll
    // accepted them), and a last line without '\n'.
    TempObj layout{"layout.obj"};
    layout.write("v\t0.1 -2.5e-3 1e2\r\nv 1 0 0#comment\r\n\v v +0 1 0 \f\r\n\r\nf +1 2\t-1");
    const Mesh laid_out = load_obj(layout.path());
    assert(laid_out.vertices.size() == 3);
    assert(laid_out.faces.size() == 1);
    assert((laid_out.faces[0] == Mesh::Face{0, 1, 2}));
    // Coordinates are bit-identical to std::stod's.
    assert((laid_out.vertices[0] ==
            Point3{std::stod("0.1"), std::stod("-2.5e-3"), std::stod("1e2")}));
    assert((laid_out.vertices[2] == Point3{0.0, 1.0, 0.0}));

    TempObj empty{"empty.obj"};
    empty.write("");
    const Mesh empty_mesh = load_obj(empty.path());
    assert(empty_mesh.vertices.empty() && empty_mesh.faces.empty());

    // Rejected as before. "1e-400" underflows: std::stod reported ERANGE as an
    // error, and the parser keeps that. A bad fifth coordinate is reported even
    // though the count is wrong too.
    for (const std::string& contents : {
             std::string{"v 0 0 0\nv 1 0 0\nv 0 1 0\nf +-1 2 3\n"},
             std::string{"v 0 0 0\nv 1 0 0\nv 0 1 0\nf + 2 3\n"},
             std::string{"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1x 2 3\n"},
             std::string{"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 99999999999999999999 2 3\n"},
             std::string{"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/2 2/1 3/1\n"},
             std::string{"v 0 0 1e-400\n"},
             std::string{"v 0 0 0 1 x\n"},
             std::string{"v 0 0 0.5.5\n"},
             std::string{"v 0 0\n"},
         }) {
        TempObj rejected{"rejected.obj"};
        rejected.write(contents);
        assert_throws<std::invalid_argument>([&] {
            static_cast<void>(load_obj(rejected.path()));
        });
    }

    assert_throws<std::runtime_error>([&] {
        static_cast<void>(load_obj(valid.path().string() + ".missing"));
    });
}
