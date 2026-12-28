#pragma once

// Data layouts the GPU reads. Only for .cu files: uses CUDA's float3/float4.
//
// Every struct is copied to the GPU as raw bytes: trivially copyable, fixed-size
// types only (std::uint32_t, float, float3/float4; never size_t, bool or double).
// Each has a static_assert on its size so layout changes are deliberate.
//
// Hot data (read for every candidate during traversal) is packed into aligned
// float4s: one 16-byte load each. Cold data (read for the closest hit only)
// lives in separate arrays.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda_runtime.h>

#include "accel/Bvh.h"
#include "geometry/Geometry.h"
#include "rendering/Camera.h"

namespace pathtracer {

// D1. Materials: one tagged struct. Read once per bounce, so size matters
// little and one struct is the simplest to convert and switch on.
enum class GpuMaterialType : std::uint32_t { lambertian, metal, dielectric, emission };

struct GpuMaterial {
    // Lambertian: albedo. Metal: reflectance. Emission: radiance.
    // Dielectric: (1, 1, 1), so the throughput multiply leaves glass unchanged.
    float3 color;
    float ior;  // dielectric only
    GpuMaterialType type;
};
static_assert(sizeof(GpuMaterial) == 20);

// D2. Spheres: hot center + radius in one float4; materials in a separate
// std::uint32_t array, read only for the closest hit.
struct GpuSphere {
    float4 center_radius;  // xyz = center, w = radius
};
static_assert(sizeof(GpuSphere) == 16);

// D3. Triangles, hot: the 12 Baldwin-Weber coefficients as three float4 rows
// (three 16-byte loads). rows[r] = m[4r .. 4r+3] of TriangleTransform:
// rows[0] and rows[1] give the barycentrics, rows[2] the plane (read first).
struct GpuTriangle {
    float4 rows[3];
};
static_assert(sizeof(GpuTriangle) == 48);

// D3. Triangles, cold: geometric normal and material, for the closest hit.
// Aligned to 16 so the whole struct is one load.
struct alignas(16) GpuTriangleInfo {
    float3 normal;
    std::uint32_t material;
};
static_assert(sizeof(GpuTriangleInfo) == 16);

// D4. BVH nodes (experiment 017): one 64-byte node per *interior* node of the
// CPU BVH, holding the bounds of both children (the layout of Aila & Laine
// 2009). Visiting a node is one 64-byte load (four float4), after which both
// child boxes can be tested; the CPU's 32-byte layout needed the popped node
// first (for its child index), then each child's bounds: two dependent loads.
// Same total size: half as many nodes, twice as large.
//
// Bounds are the CPU's float bounds (rounded outward), unchanged, so the GPU
// tests the same boxes. Leaves have no node of their own: a leaf child is
// described entirely by its reference (see gpu_bvh_leaf_ref).
struct alignas(16) GpuBvhNode {
    float4 left_xy;   // left child:  min.x, max.x, min.y, max.y
    float4 right_xy;  // right child: min.x, max.x, min.y, max.y
    float4 z;         // left min.z, left max.z, right min.z, right max.z
    uint4 children;   // x = left ref, y = right ref; z, w unused (0)
};
static_assert(sizeof(GpuBvhNode) == 64);

// A child reference (also what the traversal stack holds), 32 bits:
//   interior: index into the GpuBvhNode array (bit 31 clear);
//   leaf:     bit 31 set, primitive count in bits 24-30 (1..127), index of
//             the first primitive in bvh_primitives in bits 0-23.
// convert_scene throws for BVHs that do not fit (more than 2^24 primitive
// references, or a leaf with more than 127 primitives).
inline constexpr std::uint32_t gpu_bvh_leaf_flag = 0x80000000u;
inline constexpr std::uint32_t gpu_bvh_max_leaf_count = 127;
inline constexpr std::uint32_t gpu_bvh_max_leaf_first = (1u << 24) - 1;

__host__ __device__ constexpr std::uint32_t gpu_bvh_leaf_ref(std::uint32_t first,
                                                             std::uint32_t count) {
    return gpu_bvh_leaf_flag | (count << 24) | first;
}
__host__ __device__ constexpr bool gpu_bvh_is_leaf(std::uint32_t ref) {
    return (ref & gpu_bvh_leaf_flag) != 0;
}
__host__ __device__ constexpr std::uint32_t gpu_bvh_leaf_first(std::uint32_t ref) {
    return ref & gpu_bvh_max_leaf_first;
}
__host__ __device__ constexpr std::uint32_t gpu_bvh_leaf_count(std::uint32_t ref) {
    return (ref >> 24) & gpu_bvh_max_leaf_count;
}

// D5. Primitive references: same {kind, index} layout as PrimitiveRef, 8 bytes.
// Packing into 4 bytes is a possible later experiment.
enum class GpuPrimitiveKind : std::uint32_t { sphere, triangle };
static_assert(static_cast<std::uint32_t>(GpuPrimitiveKind::sphere)
              == static_cast<std::uint32_t>(PrimitiveKind::sphere));
static_assert(static_cast<std::uint32_t>(GpuPrimitiveKind::triangle)
              == static_cast<std::uint32_t>(PrimitiveKind::triangle));

struct GpuPrimitiveRef {
    GpuPrimitiveKind kind;
    std::uint32_t index;
};
static_assert(sizeof(GpuPrimitiveRef) == sizeof(PrimitiveRef));
static_assert(offsetof(GpuPrimitiveRef, kind) == offsetof(PrimitiveRef, kind));
static_assert(offsetof(GpuPrimitiveRef, index) == offsetof(PrimitiveRef, index));

// D6. Camera: CameraFrame in float. Passed by value as a kernel argument.
// The center of pixel (x, y) is upper_left + x * pixel_dx + y * pixel_dy.
struct GpuCamera {
    float3 origin;
    float3 upper_left;
    float3 pixel_dx;
    float3 pixel_dy;
};
static_assert(sizeof(GpuCamera) == 48);

[[nodiscard]] inline float3 to_float3(const Vec3& v) {
    return make_float3(static_cast<float>(v.x()), static_cast<float>(v.y()),
                       static_cast<float>(v.z()));
}

[[nodiscard]] inline GpuCamera to_gpu_camera(const CameraFrame& frame) {
    return {to_float3(frame.origin), to_float3(frame.upper_left),
            to_float3(frame.pixel_delta_x), to_float3(frame.pixel_delta_y)};
}

// Every type above is uploaded with cudaMemcpy.
static_assert(std::is_trivially_copyable_v<GpuMaterial>);
static_assert(std::is_trivially_copyable_v<GpuSphere>);
static_assert(std::is_trivially_copyable_v<GpuTriangle>);
static_assert(std::is_trivially_copyable_v<GpuTriangleInfo>);
static_assert(std::is_trivially_copyable_v<GpuBvhNode>);
static_assert(std::is_trivially_copyable_v<GpuPrimitiveRef>);

}  // namespace pathtracer
