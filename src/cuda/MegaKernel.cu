#include "cuda/MegaKernel.h"

#include "cuda/CudaCheck.h"
#include "cuda/GpuIntersect.h"
#include "cuda/GpuMath.h"
#include "cuda/GpuRandom.h"

namespace pathtracer {
namespace {

// Same value as the CPU (PathIntegrator.cpp): hits closer than this to the
// ray origin are ignored.
constexpr float minimum_hit_distance = 0.001f;

// What the bounce loop needs about the closest hit.
struct SurfaceHit {
    float3 point;
    float3 normal;  // unit, facing against the incoming ray
    bool front_face;
    std::uint32_t material;
    // How far a new ray's origin must move off the surface to be clear of the
    // float rounding error in `point` (see offset_origin).
    float error;
};

// Bound on the rounding error of float coordinates of size `magnitude`:
// FLT_EPSILON (2^-23) is the relative spacing of floats; 2x is the margin.
// About 0.05 for bench_teapot's radius-1e5 ground (a scene ~100 units across)
// and far below minimum_hit_distance for unit-sized geometry.
__device__ __forceinline__ float float_error(float magnitude) {
    return 2.0f * 1.1920929e-7f * magnitude;
}

// Builds the hit record once per ray, like the CPU's make_hit_record.
__device__ __forceinline__ SurfaceHit surface_hit(const GpuSceneView& scene, const GpuRay& ray,
                                                  const GpuHit& hit) {
    SurfaceHit s;
    s.point = ray.origin + hit.t * ray.direction;
    float3 outward;
    if (hit.kind == GpuPrimitiveKind::sphere) {
        // A point on a sphere is computed from its center: the error scales
        // with the center's coordinates and the radius, not just the point.
        // This is what matters for huge "ground" spheres (radius 1e3 to 1e5).
        const float4 sphere = scene.spheres[hit.index].center_radius;
        outward = (s.point - xyz(sphere)) / sphere.w;
        s.material = scene.sphere_materials[hit.index];
        s.error = float_error(max_abs_component(xyz(sphere)) + sphere.w
                              + max_abs_component(s.point));
    } else {
        const GpuTriangleInfo info = scene.triangle_info[hit.index];
        outward = info.normal;
        s.material = info.material;
        s.error = float_error(max_abs_component(s.point));
    }
    // The CPU's set_face_normal.
    s.front_face = dot(ray.direction, outward) < 0.0f;
    s.normal = s.front_face ? outward : -outward;
    return s;
}

// Moves a new ray's origin off the surface, to the side the ray leaves on, so
// the ray cannot hit the surface it starts on. The CPU (double) needs only
// minimum_hit_distance; in float the error near a radius-1e5 sphere is about
// 0.01, ten times that distance.
__device__ __forceinline__ float3 offset_origin(const SurfaceHit& s, float3 direction) {
    return s.point + (dot(direction, s.normal) > 0.0f ? s.error : -s.error) * s.normal;
}

__device__ __forceinline__ float3 sky_color(float3 direction) {
    const float3 unit = normalize(direction);
    const float blend = 0.5f * (unit.y + 1.0f);
    return (1.0f - blend) * make_float3(1.0f, 1.0f, 1.0f) + blend * make_float3(0.5f, 0.7f, 1.0f);
}

__device__ __forceinline__ float schlick_reflectance(float cosine, float index_of_refraction) {
    float r0 = (1.0f - index_of_refraction) / (1.0f + index_of_refraction);
    r0 *= r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// One camera sample: PathIntegrator::trace, iterative, in float. Draws random
// numbers in exactly the CPU's order, so both backends follow the same paths
// (until float and double rounding take different branches).
__device__ float3 trace(const GpuSceneView& scene, GpuRay ray, Pcg32& rng, int max_bounces,
                        unsigned& rays) {
    float3 throughput = make_float3(1.0f, 1.0f, 1.0f);

    for (int bounce = 0; bounce <= max_bounces; ++bounce) {
        ++rays;
        const GpuHit hit = closest_hit(scene, ray, minimum_hit_distance, gpu_no_hit);
        if (!hit.found) {
            return throughput * sky_color(ray.direction);
        }
        const SurfaceHit s = surface_hit(scene, ray, hit);
        const GpuMaterial material = scene.materials[s.material];
        if (material.type == GpuMaterialType::emission) {
            return throughput * material.color;
        }
        if (bounce == max_bounces) {
            return make_float3(0.0f, 0.0f, 0.0f);
        }

        float3 direction;
        switch (material.type) {
        case GpuMaterialType::lambertian:
            direction = sample_cosine_hemisphere(rng, s.normal);
            break;
        case GpuMaterialType::metal:
            direction = reflect(ray.direction, s.normal);
            break;
        default: {  // dielectric
            const float3 unit_direction = normalize(ray.direction);
            const float ior = material.ior;
            const float refraction_ratio = s.front_face ? 1.0f / ior : ior;
            const float cos_theta = fminf(dot(-unit_direction, s.normal), 1.0f);
            const float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
            const bool cannot_refract = refraction_ratio * sin_theta > 1.0f;
            // Short-circuits like the CPU: no random number when it must reflect.
            const bool should_reflect =
                cannot_refract || schlick_reflectance(cos_theta, ior) > pcg32_next_float(rng);
            direction = should_reflect ? reflect(unit_direction, s.normal)
                                       : refract(unit_direction, s.normal, refraction_ratio);
            break;
        }
        }
        // Dielectric color is (1, 1, 1), so one multiply covers all three.
        throughput = throughput * material.color;
        ray = GpuRay{offset_origin(s, direction), direction};
    }
    return make_float3(0.0f, 0.0f, 0.0f);
}

// Adds samples [sample_begin, sample_end) of pixel (x, y), index `pixel`
// (= y * width + x), to its sum, and
// the rays traced to `rays`. Shared by both kernels, so they produce the same
// image bit for bit.
__device__ __forceinline__ void render_pixel(const GpuSceneView& scene, const MegaKernelParams& p,
                                             int x, int y, std::uint32_t pixel,
                                             float4* accumulation, unsigned& rays) {
    // Start from the sum of earlier launches and add samples one at a time:
    // the float additions happen in the same order however the samples are
    // split into launches, so the image does not depend on the batch size.
    float3 sum = xyz(accumulation[pixel]);
    for (std::uint32_t sample = p.sample_begin; sample < p.sample_end; ++sample) {
        Pcg32 rng = pcg32_for_sample(p.seed, pixel, sample);
        float offset_x = 0.0f;
        float offset_y = 0.0f;
        if (p.jitter) {
            offset_x = pcg32_next_float(rng) - 0.5f;
            offset_y = pcg32_next_float(rng) - 0.5f;
        }
        // Camera::ray_for_pixel.
        const float3 target = p.camera.upper_left
            + (static_cast<float>(x) + offset_x) * p.camera.pixel_dx
            + (static_cast<float>(y) + offset_y) * p.camera.pixel_dy;
        const GpuRay ray{p.camera.origin, normalize(target - p.camera.origin)};
        sum += trace(scene, ray, rng, p.max_bounces, rays);
    }
    accumulation[pixel] = make_float4(sum.x, sum.y, sum.z, 0.0f);
}

// One thread per pixel; the hardware block scheduler hands out blocks.
__global__ void megakernel(GpuSceneView scene, MegaKernelParams p, float4* accumulation,
                           unsigned long long* ray_count) {
    int x;
    int y;
    std::uint32_t pixel;
    if (p.linear_pixels) {
        // 1D grid over the pixels in row-major order: no idle threads at the
        // end of rows, but a warp can span two rows.
        pixel = blockIdx.x * blockDim.x + threadIdx.x;
        if (pixel >= static_cast<std::uint32_t>(p.width) * p.height) {
            return;
        }
        x = static_cast<int>(pixel % p.width);
        y = static_cast<int>(pixel / p.width);
    } else {
        x = blockIdx.x * blockDim.x + threadIdx.x;
        y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= p.width || y >= p.height) {
            return;
        }
        pixel = static_cast<std::uint32_t>(y) * p.width + x;
    }
    unsigned rays = 0;
    render_pixel(scene, p, x, y, pixel, accumulation, rays);

    // One atomic per warp instead of per thread: sum the warp's counts first.
    // Threads that returned above are not in the mask.
    const unsigned mask = __activemask();
    const unsigned warp_rays = __reduce_add_sync(mask, rays);
    if ((threadIdx.x + threadIdx.y * blockDim.x) % 32 == __ffs(mask) - 1) {
        atomicAdd(ray_count, static_cast<unsigned long long>(warp_rays));
    }
}

// Persistent threads (Aila & Laine 2009): the grid is only as large as the
// GPU can keep resident, and each warp loops, taking the next 8x4 pixel tile
// from a global counter until none are left. A warp that finishes early
// starts new work at once, instead of its slot waiting until every warp of
// its block is done (the block scheduler frees resources per block).
// 8x4 tiles keep the warp footprint of the default 8x16 blocks (015).
// Blocks must be 1D with a multiple of 32 threads.
constexpr int tile_width = 8;
constexpr int tile_height = 4;
static_assert(tile_width * tile_height == 32);

__global__ void megakernel_persistent(GpuSceneView scene, MegaKernelParams p,
                                      float4* accumulation, unsigned long long* ray_count,
                                      unsigned* next_tile) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned tiles_x = (p.width + tile_width - 1) / tile_width;
    const unsigned tiles = tiles_x * ((p.height + tile_height - 1) / tile_height);
    unsigned rays = 0;
    while (true) {
        // One atomic per warp; the tile index is broadcast to all lanes. The
        // whole warp leaves the loop together, so all 32 lanes are active at
        // every __shfl_sync and at the reduction below.
        unsigned tile = 0;
        if (lane == 0) {
            tile = atomicAdd(next_tile, 1u);
        }
        tile = __shfl_sync(0xffffffffu, tile, 0);
        if (tile >= tiles) {
            break;
        }
        const int x = static_cast<int>((tile % tiles_x) * tile_width + lane % tile_width);
        const int y = static_cast<int>((tile / tiles_x) * tile_height + lane / tile_width);
        if (x < p.width && y < p.height) {
            render_pixel(scene, p, x, y, static_cast<std::uint32_t>(y) * p.width + x,
                         accumulation, rays);
        }
    }
    const unsigned warp_rays = __reduce_add_sync(0xffffffffu, rays);
    if (lane == 0) {
        atomicAdd(ray_count, static_cast<unsigned long long>(warp_rays));
    }
}

}  // namespace

MegaKernelResources megakernel_resources(dim3 block, bool persistent) {
    const void* kernel = persistent ? reinterpret_cast<const void*>(megakernel_persistent)
                                    : reinterpret_cast<const void*>(megakernel);
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, kernel, static_cast<int>(block.x * block.y * block.z), 0));
    return {attributes.numRegs, attributes.localSizeBytes, blocks};
}

void launch_megakernel_persistent(const GpuSceneView& scene, const MegaKernelParams& params,
                                  int block_threads, int blocks, float4* accumulation,
                                  unsigned long long* ray_count, unsigned* next_tile,
                                  cudaStream_t stream) {
    // The counter starts at 0 for every launch; queued on the same stream, so
    // it happens after the previous launch finished.
    CUDA_CHECK(cudaMemsetAsync(next_tile, 0, sizeof(unsigned), stream));
    megakernel_persistent<<<blocks, block_threads, 0, stream>>>(scene, params, accumulation,
                                                                ray_count, next_tile);
    CUDA_CHECK(cudaGetLastError());
}

void launch_megakernel(const GpuSceneView& scene, const MegaKernelParams& params, dim3 block,
                       float4* accumulation, unsigned long long* ray_count, cudaStream_t stream) {
    dim3 grid;
    if (params.linear_pixels) {
        const unsigned pixels = static_cast<unsigned>(params.width) * params.height;
        grid = dim3((pixels + block.x - 1) / block.x);
    } else {
        grid = dim3((params.width + block.x - 1) / block.x,
                    (params.height + block.y - 1) / block.y);
    }
    megakernel<<<grid, block, 0, stream>>>(scene, params, accumulation, ray_count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace pathtracer
