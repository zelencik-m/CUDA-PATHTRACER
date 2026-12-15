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

// D4. BVH nodes: byte-for-byte copy of the CPU BvhNode, so bvh.nodes() is
// copied without conversion and week 3's layout experiment has the CPU
// layout as its baseline.
struct GpuBvhNode {
    float min[3];
    std::uint32_t first_or_left;  // leaf: first primitive; interior: left child
    float max[3];
    std::uint32_t count;          // 0 for interior nodes
};
static_assert(sizeof(GpuBvhNode) == sizeof(BvhNode));
static_assert(offsetof(GpuBvhNode, min) == offsetof(BvhNode, min));
static_assert(offsetof(GpuBvhNode, first_or_left) == offsetof(BvhNode, first_or_left));
static_assert(offsetof(GpuBvhNode, max) == offsetof(BvhNode, max));
static_assert(offsetof(GpuBvhNode, count) == offsetof(BvhNode, count));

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
