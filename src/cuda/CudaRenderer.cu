#include "cuda/CudaRenderer.h"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cuda/CudaCheck.h"
#include "cuda/DeviceBuffer.h"
#include "cuda/GpuScene.h"
#include "cuda/MegaKernel.h"
#include "rendering/Camera.h"
#include "rendering/RenderStats.h"

namespace pathtracer {

CudaDeviceInfo cuda_device_info() {
    // Fails with the real reason (no device, driver too old, ...) instead of
    // a generic message.
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        throw std::runtime_error("no CUDA-capable device found");
    }

    // Only the device render_cuda will use; cudaSetDevice would change it.
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));

    // Clock rates are attributes, not cudaDeviceProp fields, in recent CUDA.
    int core_clock_khz = 0;
    int memory_clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device));

    // The first call that needs a context creates it (about 0.1-0.3 s), so the
    // CUDA initialization cost is paid here, before rendering is timed.
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    CudaDeviceInfo info;
    info.index = device;
    info.name = p.name;
    info.compute_major = p.major;
    info.compute_minor = p.minor;
    info.sm_count = p.multiProcessorCount;
    info.total_memory_bytes = total_bytes;
    info.free_memory_bytes = free_bytes;
    info.core_clock_mhz = core_clock_khz / 1000;
    info.memory_clock_mhz = memory_clock_khz / 1000;
    info.memory_bus_bits = p.memoryBusWidth;
    // kHz * 1e3 = transfers/s per pin pair; * 2 (DDR) * bus bytes; / 1e9 = GB/s.
    info.peak_bandwidth_gb_s =
        2.0 * memory_clock_khz * 1e3 * (p.memoryBusWidth / 8.0) / 1e9;
    info.l2_cache_bytes = static_cast<std::size_t>(p.l2CacheSize);
    info.shared_memory_per_block_bytes = p.sharedMemPerBlock;
    info.max_threads_per_block = p.maxThreadsPerBlock;
    info.warp_size = p.warpSize;
    return info;
}

CudaRenderResult render_cuda(const Scene& scene, const RenderConfig& config) {
    // init_s is measured by the caller (main), before its render timer starts.
    GpuTimings timings;

    // Safety net for callers that did not create the context first (tests):
    // cudaFree(nullptr) creates it if needed and otherwise does nothing, so
    // context creation is never counted as upload time.
    CUDA_CHECK(cudaFree(nullptr));

    const Stopwatch convert_timer;
    const GpuSceneHost host_scene = convert_scene(scene);
    timings.convert_s = convert_timer.elapsed_seconds();

    // cudaMemcpy returns once the copy is done, so a host timer is accurate.
    const Stopwatch upload_timer;
    const GpuSceneDevice device_scene = upload_scene(host_scene);
    timings.upload_s = upload_timer.elapsed_seconds();
    timings.scene_bytes = device_scene.bytes();

    const int width = config.width;
    const int height = config.height;
    const std::size_t pixel_count = static_cast<std::size_t>(width) * height;

    // Same camera as the CPU renderer, converted to float after the double math.
    const Camera camera(width, height, config.vertical_fov_degrees, config.camera_position,
                        config.camera_target, config.camera_up);

    // Per-pixel sum of linear RGB over all samples, and the number of rays.
    // Both start at zero: the kernel adds to them.
    DeviceBuffer<float4> accumulation(pixel_count);
    CUDA_CHECK(cudaMemset(accumulation.get(), 0, accumulation.bytes()));
    DeviceBuffer<unsigned long long> ray_count(1);
    CUDA_CHECK(cudaMemset(ray_count.get(), 0, ray_count.bytes()));

    MegaKernelParams params{};
    params.camera = to_gpu_camera(camera.frame());
    params.width = width;
    params.height = height;
    params.max_bounces = config.max_bounces;
    params.seed = config.seed;
    params.sample_begin = 0;
    params.sample_end = static_cast<std::uint32_t>(config.samples_per_pixel);
    params.jitter = config.samples_per_pixel > 1;
    launch_megakernel(device_scene.view(), params, accumulation.get(), ray_count.get());

    // download() waits for the kernel; errors inside it are reported here.
    const std::vector<float4> sums = download(accumulation);
    const std::vector<unsigned long long> rays = download(ray_count);

    // Average in double, like the CPU, then the shared Image code applies gamma.
    Image image(width, height);
    const double inverse_spp = 1.0 / config.samples_per_pixel;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float4& sum = sums[static_cast<std::size_t>(y) * width + x];
            image.set_pixel(x, y, Color{sum.x * inverse_spp, sum.y * inverse_spp,
                                        sum.z * inverse_spp});
        }
    }
    return {std::move(image), timings, rays[0]};
}

}  // namespace pathtracer
