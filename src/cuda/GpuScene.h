#pragma once

// Converting a Scene to the GPU format and uploading it. Only for .cu files.
//
//   GpuSceneHost    the converted arrays in host memory. Pure CPU code, so it
//                   can be tested value by value against the Scene.
//   GpuSceneDevice  owns the device copies: one DeviceBuffer per array. Must
//                   live as long as rendering does; freed automatically.
//   GpuSceneView    what kernels receive, by value: raw device pointers and
//                   counts, owning nothing (like std::span). Must not outlive
//                   the GpuSceneDevice it came from.
//
// No BVH (--accel none): both BVH arrays are empty and bvh_node_count is 0;
// kernels then test every primitive (brute force).
// Empty arrays may have null device pointers: kernels check counts before
// reading.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cuda/DeviceBuffer.h"
#include "cuda/GpuTypes.h"
#include "scene/Scene.h"

namespace pathtracer {

struct GpuSceneView {
    const GpuMaterial* materials;
    std::uint32_t material_count;

    const GpuSphere* spheres;
    const std::uint32_t* sphere_materials;  // sphere_count entries
    std::uint32_t sphere_count;

    const GpuTriangle* triangles;
    const GpuTriangleInfo* triangle_info;  // triangle_count entries
    std::uint32_t triangle_count;

    // Interior nodes only. Traversal starts at bvh_root, a child reference
    // (GpuTypes.h): node 0 if the root is interior, a leaf reference if the
    // whole BVH is one leaf (then bvh_node_count is 0).
    const GpuBvhNode* bvh_nodes;
    std::uint32_t bvh_node_count;
    std::uint32_t bvh_root;
    const GpuPrimitiveRef* bvh_primitives;
    std::uint32_t bvh_primitive_count;  // 0: no BVH (brute force)
};

struct GpuSceneHost {
    std::vector<GpuMaterial> materials;
    std::vector<GpuSphere> spheres;
    std::vector<std::uint32_t> sphere_materials;
    std::vector<GpuTriangle> triangles;
    std::vector<GpuTriangleInfo> triangle_info;
    std::vector<GpuBvhNode> bvh_nodes;
    std::uint32_t bvh_root{0};
    std::vector<GpuPrimitiveRef> bvh_primitives;
};

// An aggregate: DeviceBuffer has no default constructor, so build it in one
// expression (see upload_scene).
struct GpuSceneDevice {
    DeviceBuffer<GpuMaterial> materials;
    DeviceBuffer<GpuSphere> spheres;
    DeviceBuffer<std::uint32_t> sphere_materials;
    DeviceBuffer<GpuTriangle> triangles;
    DeviceBuffer<GpuTriangleInfo> triangle_info;
    DeviceBuffer<GpuBvhNode> bvh_nodes;
    DeviceBuffer<GpuPrimitiveRef> bvh_primitives;
    std::uint32_t bvh_root;

    [[nodiscard]] GpuSceneView view() const;
    // Total bytes on the GPU, for the "gpu scene" header row.
    [[nodiscard]] std::size_t bytes() const;
};

// Pure CPU: converts doubles to floats, variants to tagged structs, ids to
// uint32, and the CPU BVH to 64-byte two-child nodes. Throws
// std::invalid_argument for data the GPU format cannot hold.
[[nodiscard]] GpuSceneHost convert_scene(const Scene& scene);

// Allocates and copies every array. Throws std::runtime_error on CUDA errors.
[[nodiscard]] GpuSceneDevice upload_scene(const GpuSceneHost& host);

}  // namespace pathtracer
