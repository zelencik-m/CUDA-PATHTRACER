#include "cuda/GpuScene.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>

namespace pathtracer {
namespace {

// Ids and sizes are size_t on the CPU. Throw rather than wrap to a wrong value.
std::uint32_t to_u32(std::size_t value, const char* what) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string(what) + " does not fit in 32 bits");
    }
    return static_cast<std::uint32_t>(value);
}

GpuMaterial convert_material(const Material& material) {
    if (const auto* lambertian = std::get_if<Lambertian>(&material)) {
        return {to_float3(lambertian->albedo), 0.0f, GpuMaterialType::lambertian};
    }
    if (const auto* metal = std::get_if<Metal>(&material)) {
        return {to_float3(metal->reflectance), 0.0f, GpuMaterialType::metal};
    }
    if (const auto* dielectric = std::get_if<Dielectric>(&material)) {
        // White, so the throughput multiply leaves glass unchanged.
        return {make_float3(1.0f, 1.0f, 1.0f),
                static_cast<float>(dielectric->index_of_refraction),
                GpuMaterialType::dielectric};
    }
    // Throws std::bad_variant_access if a new material type is not handled above.
    const auto& emission = std::get<Emission>(material);
    return {to_float3(emission.radiance), 0.0f, GpuMaterialType::emission};
}

// Copies a CPU array into a GPU array of identical layout (checked by the
// static_asserts in GpuTypes.h).
template <typename Gpu, typename Cpu>
void copy_bytes(std::vector<Gpu>& out, std::span<const Cpu> in) {
    static_assert(sizeof(Gpu) == sizeof(Cpu));
    out.resize(in.size());
    if (!in.empty()) {
        std::memcpy(out.data(), in.data(), in.size_bytes());
    }
}

// The CPU BVH (32-byte nodes, children of node i at left and left + 1) as
// 64-byte nodes that hold both children's bounds. Interior nodes keep their
// relative order, so the root stays node 0.
void convert_bvh(const Bvh& bvh, GpuSceneHost& host) {
    const std::span<const BvhNode> nodes = bvh.nodes();
    if (nodes.empty()) {
        return;
    }
    if (bvh.primitives().size() > gpu_bvh_max_leaf_first + 1) {
        throw std::invalid_argument("BVH has more primitive references than the GPU format "
                                    "can address (2^24)");
    }
    // GPU node index of every interior CPU node.
    std::vector<std::uint32_t> gpu_index(nodes.size(), 0);
    std::uint32_t interior = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (!nodes[i].is_leaf()) {
            gpu_index[i] = interior++;
        }
    }
    const auto ref = [&](std::uint32_t cpu_index) {
        const BvhNode& node = nodes[cpu_index];
        if (!node.is_leaf()) {
            return gpu_index[cpu_index];
        }
        if (node.count > gpu_bvh_max_leaf_count) {
            throw std::invalid_argument("BVH leaf with " + std::to_string(node.count)
                                        + " primitives; the GPU format allows "
                                        + std::to_string(gpu_bvh_max_leaf_count));
        }
        return gpu_bvh_leaf_ref(node.first_or_left, node.count);
    };

    host.bvh_root = ref(0);
    host.bvh_nodes.reserve(interior);
    for (const BvhNode& node : nodes) {
        if (node.is_leaf()) {
            continue;
        }
        const BvhNode& left = nodes[node.first_or_left];
        const BvhNode& right = nodes[node.first_or_left + 1];
        host.bvh_nodes.push_back(GpuBvhNode{
            .left_xy = make_float4(left.min[0], left.max[0], left.min[1], left.max[1]),
            .right_xy = make_float4(right.min[0], right.max[0], right.min[1], right.max[1]),
            .z = make_float4(left.min[2], left.max[2], right.min[2], right.max[2]),
            .children = make_uint4(ref(node.first_or_left), ref(node.first_or_left + 1), 0, 0),
        });
    }
}

}  // namespace

GpuSceneHost convert_scene(const Scene& scene) {
    GpuSceneHost host;

    const std::span<const Material> materials = scene.materials();
    host.materials.reserve(materials.size());
    for (const Material& material : materials) {
        host.materials.push_back(convert_material(material));
    }

    const std::span<const Sphere> spheres = scene.spheres();
    host.spheres.reserve(spheres.size());
    host.sphere_materials.reserve(spheres.size());
    for (const Sphere& sphere : spheres) {
        host.spheres.push_back({make_float4(
            static_cast<float>(sphere.center.x()), static_cast<float>(sphere.center.y()),
            static_cast<float>(sphere.center.z()), static_cast<float>(sphere.radius))});
        host.sphere_materials.push_back(to_u32(sphere.material_id, "sphere material id"));
    }

    // triangles[i] and triangle_transforms[i] are the same triangle.
    const GeometryView geometry = scene.geometry();
    host.triangles.reserve(geometry.triangles.size());
    host.triangle_info.reserve(geometry.triangles.size());
    for (std::size_t i = 0; i < geometry.triangles.size(); ++i) {
        // Convert the double coefficients; recomputing them in float would add
        // rounding error.
        const auto& m = geometry.triangle_transforms[i].m;
        GpuTriangle triangle{};
        for (std::size_t r = 0; r < 3; ++r) {
            triangle.rows[r] = make_float4(
                static_cast<float>(m[4 * r + 0]), static_cast<float>(m[4 * r + 1]),
                static_cast<float>(m[4 * r + 2]), static_cast<float>(m[4 * r + 3]));
        }
        host.triangles.push_back(triangle);

        const Triangle& cpu = geometry.triangles[i];
        host.triangle_info.push_back(
            {to_float3(cpu.normal), to_u32(cpu.material_id, "triangle material id")});
    }

    if (scene.has_bvh()) {
        convert_bvh(scene.bvh(), host);
        copy_bytes(host.bvh_primitives, scene.bvh().primitives());
    }

    // The view stores counts as uint32.
    (void)to_u32(host.materials.size(), "material count");
    (void)to_u32(host.spheres.size(), "sphere count");
    (void)to_u32(host.triangles.size(), "triangle count");
    (void)to_u32(host.bvh_nodes.size(), "BVH node count");
    (void)to_u32(host.bvh_primitives.size(), "BVH primitive count");

    return host;
}

GpuSceneDevice upload_scene(const GpuSceneHost& host) {
    // One expression: if an upload throws, the buffers already made are freed.
    return GpuSceneDevice{
        .materials = upload<GpuMaterial>(host.materials),
        .spheres = upload<GpuSphere>(host.spheres),
        .sphere_materials = upload<std::uint32_t>(host.sphere_materials),
        .triangles = upload<GpuTriangle>(host.triangles),
        .triangle_info = upload<GpuTriangleInfo>(host.triangle_info),
        .bvh_nodes = upload<GpuBvhNode>(host.bvh_nodes),
        .bvh_primitives = upload<GpuPrimitiveRef>(host.bvh_primitives),
        .bvh_root = host.bvh_root,
    };
}

// The casts are safe: convert_scene checked every count fits in 32 bits.
GpuSceneView GpuSceneDevice::view() const {
    return GpuSceneView{
        .materials = materials.get(),
        .material_count = static_cast<std::uint32_t>(materials.count()),
        .spheres = spheres.get(),
        .sphere_materials = sphere_materials.get(),
        .sphere_count = static_cast<std::uint32_t>(spheres.count()),
        .triangles = triangles.get(),
        .triangle_info = triangle_info.get(),
        .triangle_count = static_cast<std::uint32_t>(triangles.count()),
        .bvh_nodes = bvh_nodes.get(),
        .bvh_node_count = static_cast<std::uint32_t>(bvh_nodes.count()),
        .bvh_root = bvh_root,
        .bvh_primitives = bvh_primitives.get(),
        .bvh_primitive_count = static_cast<std::uint32_t>(bvh_primitives.count()),
    };
}

std::size_t GpuSceneDevice::bytes() const {
    return materials.bytes() + spheres.bytes() + sphere_materials.bytes()
        + triangles.bytes() + triangle_info.bytes() + bvh_nodes.bytes()
        + bvh_primitives.bytes();
}

}  // namespace pathtracer
