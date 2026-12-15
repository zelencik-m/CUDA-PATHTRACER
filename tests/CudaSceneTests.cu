// Tests for the GPU scene format. A .cu file (compiled by nvcc) so it can use
// the structs in GpuTypes.h directly.

#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cuda/GpuScene.h"
#include "scene/SceneLoader.h"

#ifndef PATHTRACER_SOURCE_DIR
#error "PATHTRACER_SOURCE_DIR must be defined by CMake"
#endif

namespace {
using namespace pathtracer;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

Scene load_without_bvh(const char* relative_path) {
    LoadedScene loaded =
        load_scene(std::filesystem::path(PATHTRACER_SOURCE_DIR) / relative_path);
    return std::move(loaded.scene);
}

// A benchmark scene with its BVH built, as main() prepares it.
Scene load(const char* relative_path) {
    Scene scene = load_without_bvh(relative_path);
    scene.build_bvh();
    return scene;
}

// The conversion is a plain cast, so exact equality is the right test.
bool same(float gpu, double cpu) { return gpu == static_cast<float>(cpu); }

bool same(float3 gpu, const Vec3& cpu) {
    return same(gpu.x, cpu.x()) && same(gpu.y, cpu.y()) && same(gpu.z, cpu.z());
}

bool same(float4 gpu, double x, double y, double z, double w) {
    return same(gpu.x, x) && same(gpu.y, y) && same(gpu.z, z) && same(gpu.w, w);
}

// Byte equality of two arrays of the same type and length.
template <typename A, typename B>
bool same_bytes(std::span<const A> a, std::span<const B> b) {
    return a.size_bytes() == b.size_bytes()
        && (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

void check_material(const GpuMaterial& gpu, const Material& cpu, std::size_t i) {
    const std::string where = "material " + std::to_string(i);
    if (const auto* lambertian = std::get_if<Lambertian>(&cpu)) {
        check(gpu.type == GpuMaterialType::lambertian, where + ": tag");
        check(same(gpu.color, lambertian->albedo), where + ": albedo");
    } else if (const auto* metal = std::get_if<Metal>(&cpu)) {
        check(gpu.type == GpuMaterialType::metal, where + ": tag");
        check(same(gpu.color, metal->reflectance), where + ": reflectance");
    } else if (const auto* dielectric = std::get_if<Dielectric>(&cpu)) {
        check(gpu.type == GpuMaterialType::dielectric, where + ": tag");
        check(gpu.color.x == 1.0f && gpu.color.y == 1.0f && gpu.color.z == 1.0f,
              where + ": dielectric color must be white");
        check(same(gpu.ior, dielectric->index_of_refraction), where + ": ior");
    } else {
        const auto& emission = std::get<Emission>(cpu);
        check(gpu.type == GpuMaterialType::emission, where + ": tag");
        check(same(gpu.color, emission.radiance), where + ": radiance");
    }
}

void test_convert_keeps_values() {
    const Scene scene = load("scenes/default.json");
    const GpuSceneHost host = convert_scene(scene);

    const std::span<const Material> materials = scene.materials();
    check(host.materials.size() == materials.size(), "material count");
    bool seen[4] = {};
    for (std::size_t i = 0; i < materials.size(); ++i) {
        check_material(host.materials[i], materials[i], i);
        seen[static_cast<std::size_t>(host.materials[i].type)] = true;
    }
    check(seen[0] && seen[1] && seen[2] && seen[3],
          "default.json should contain every material type");

    const std::span<const Sphere> spheres = scene.spheres();
    check(host.spheres.size() == spheres.size(), "sphere count");
    check(host.sphere_materials.size() == spheres.size(), "sphere material count");
    for (std::size_t i = 0; i < spheres.size(); ++i) {
        const Sphere& s = spheres[i];
        const std::string where = "sphere " + std::to_string(i);
        check(same(host.spheres[i].center_radius, s.center.x(), s.center.y(), s.center.z(),
                   s.radius),
              where + ": center/radius");
        check(host.sphere_materials[i] == s.material_id, where + ": material id");
    }

    const GeometryView geometry = scene.geometry();
    check(!geometry.triangles.empty(), "default.json should contain triangles");
    check(host.triangles.size() == geometry.triangles.size(), "triangle count");
    check(host.triangle_info.size() == geometry.triangles.size(), "triangle info count");
    for (std::size_t i = 0; i < geometry.triangles.size(); ++i) {
        const auto& m = geometry.triangle_transforms[i].m;
        const std::string where = "triangle " + std::to_string(i);
        for (std::size_t r = 0; r < 3; ++r) {
            check(same(host.triangles[i].rows[r], m[4 * r], m[4 * r + 1], m[4 * r + 2],
                       m[4 * r + 3]),
                  where + ": row " + std::to_string(r));
        }
        check(same(host.triangle_info[i].normal, geometry.triangles[i].normal),
              where + ": normal");
        check(host.triangle_info[i].material == geometry.triangles[i].material_id,
              where + ": material id");
    }

    check(same_bytes(std::span<const GpuBvhNode>(host.bvh_nodes), scene.bvh().nodes()),
          "BVH nodes differ from the CPU BVH");
    check(same_bytes(std::span<const GpuPrimitiveRef>(host.bvh_primitives),
                     scene.bvh().primitives()),
          "BVH primitive references differ from the CPU BVH");
}

// Downloads one array and compares its bytes with what was uploaded.
template <typename T>
void check_round_trip(const DeviceBuffer<T>& device, const std::vector<T>& host,
                      const std::string& what) {
    const std::vector<T> back = download(device);
    check(same_bytes(std::span<const T>(back), std::span<const T>(host)),
          what + ": downloaded bytes differ from uploaded");
}

void round_trip(const char* path) {
    const Scene scene = load(path);
    const GpuSceneHost host = convert_scene(scene);
    const GpuSceneDevice device = upload_scene(host);
    const std::string where = std::string(path) + ": ";

    check_round_trip(device.materials, host.materials, where + "materials");
    check_round_trip(device.spheres, host.spheres, where + "spheres");
    check_round_trip(device.sphere_materials, host.sphere_materials, where + "sphere materials");
    check_round_trip(device.triangles, host.triangles, where + "triangles");
    check_round_trip(device.triangle_info, host.triangle_info, where + "triangle info");
    check_round_trip(device.bvh_nodes, host.bvh_nodes, where + "BVH nodes");
    check_round_trip(device.bvh_primitives, host.bvh_primitives, where + "BVH primitives");

    // The GPU BVH equals the CPU one, not only the host copy.
    const std::vector<GpuBvhNode> nodes = download(device.bvh_nodes);
    check(same_bytes(std::span<const GpuBvhNode>(nodes), scene.bvh().nodes()),
          where + "GPU BVH differs from the CPU BVH");

    const GpuSceneView view = device.view();
    check(view.material_count == host.materials.size(), where + "view material count");
    check(view.sphere_count == host.spheres.size(), where + "view sphere count");
    check(view.triangle_count == host.triangles.size(), where + "view triangle count");
    check(view.bvh_node_count == host.bvh_nodes.size(), where + "view BVH node count");
    check(view.bvh_primitive_count == host.bvh_primitives.size(),
          where + "view BVH primitive count");
    check(view.materials == device.materials.get() && view.spheres == device.spheres.get()
              && view.sphere_materials == device.sphere_materials.get()
              && view.triangles == device.triangles.get()
              && view.triangle_info == device.triangle_info.get()
              && view.bvh_nodes == device.bvh_nodes.get()
              && view.bvh_primitives == device.bvh_primitives.get(),
          where + "view pointers");

    const std::size_t expected_bytes =
        host.materials.size() * sizeof(GpuMaterial) + host.spheres.size() * sizeof(GpuSphere)
        + host.sphere_materials.size() * sizeof(std::uint32_t)
        + host.triangles.size() * sizeof(GpuTriangle)
        + host.triangle_info.size() * sizeof(GpuTriangleInfo)
        + host.bvh_nodes.size() * sizeof(GpuBvhNode)
        + host.bvh_primitives.size() * sizeof(GpuPrimitiveRef);
    check(device.bytes() == expected_bytes, where + "bytes()");
}

void test_upload_round_trip() {
    round_trip("scenes/default.json");
    round_trip("scenes/bench_bunny.json");
}

void test_empty_arrays() {
    {
        // No triangles.
        const Scene scene = load("scenes/light.json");
        check(scene.triangles().empty(), "light.json should have no triangles");
        const GpuSceneHost host = convert_scene(scene);
        check(host.triangles.empty() && host.triangle_info.empty(), "light.json: triangles");
        const GpuSceneDevice device = upload_scene(host);
        const GpuSceneView view = device.view();
        check(view.triangle_count == 0, "light.json: view triangle count");
        check(view.sphere_count == scene.spheres().size(), "light.json: view sphere count");
        check(download(device.triangles).empty(), "light.json: downloaded triangles");
    }
    {
        // No BVH (--accel none): zero nodes, kernels use brute force.
        const Scene scene = load_without_bvh("scenes/default.json");
        const GpuSceneHost host = convert_scene(scene);
        check(host.bvh_nodes.empty() && host.bvh_primitives.empty(), "no BVH: host arrays");
        const GpuSceneDevice device = upload_scene(host);
        const GpuSceneView view = device.view();
        check(view.bvh_node_count == 0 && view.bvh_primitive_count == 0,
              "no BVH: view counts");
        check(view.triangle_count == scene.triangles().size(), "no BVH: view triangle count");
    }
}

}  // namespace

int main() {
    try {
        test_convert_keeps_values();
        test_upload_round_trip();
        test_empty_arrays();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
