#include "cuda/CudaRenderer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
namespace {

// Owns one cudaEvent_t: a marker recorded into the GPU's work queue. The GPU
// timestamps it when it gets there, so the time between two events is GPU
// time, not the host's (kernel launches return before the kernel runs).
class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { (void)cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record() { CUDA_CHECK(cudaEventRecord(event_)); }
    void synchronize() { CUDA_CHECK(cudaEventSynchronize(event_)); }
    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_{};
};

}  // namespace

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

CudaRenderResult render_cuda(const Scene& scene, const RenderConfig& config,
                             const RenderProgressCallback& progress_callback) {
    if (config.samples_per_pixel <= 0 || config.gpu_samples_per_launch <= 0) {
        throw std::invalid_argument(
            "samples_per_pixel and gpu_samples_per_launch must be positive");
    }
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
    params.jitter = config.samples_per_pixel > 1;
    params.linear_pixels = config.gpu_block_linear;
    if (config.gpu_block_x <= 0 || config.gpu_block_y <= 0
        || config.gpu_block_x * config.gpu_block_y > 1024
        || (config.gpu_block_linear && config.gpu_block_y != 1)) {
        throw std::invalid_argument("invalid gpu block shape " + gpu_block_string(config));
    }
    const bool persistent = config.gpu_schedule == GpuSchedule::persistent;
    const int block_threads = config.gpu_block_x * config.gpu_block_y;
    if (persistent && block_threads % 32 != 0) {
        throw std::invalid_argument("--gpu-schedule persistent needs a multiple of 32 threads "
                                    "per block, got " + gpu_block_string(config));
    }
    // Persistent blocks are 1D: lanes map to pixels through 8x4 tiles.
    const dim3 block = persistent ? dim3(static_cast<unsigned>(block_threads))
                                  : dim3(static_cast<unsigned>(config.gpu_block_x),
                                         static_cast<unsigned>(config.gpu_block_y));
    const MegaKernelResources resources = megakernel_resources(block, persistent);
    timings.kernel_registers = resources.registers;
    timings.kernel_local_bytes = resources.local_bytes;
    timings.kernel_blocks_per_sm = resources.blocks_per_sm;
    timings.kernel_warps_per_sm =
        resources.blocks_per_sm * static_cast<int>((block.x * block.y + 31) / 32);

    // Persistent: exactly as many blocks as can be resident at once.
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    const int persistent_blocks = resources.blocks_per_sm * sm_count;
    DeviceBuffer<unsigned> next_tile(persistent ? 1 : 0);
    timings.kernel_grid_blocks = persistent
        ? persistent_blocks
        : (params.linear_pixels
               ? (width * height + block_threads - 1) / block_threads
               : ((width + config.gpu_block_x - 1) / config.gpu_block_x)
                     * ((height + config.gpu_block_y - 1) / config.gpu_block_y));

    // Queue every launch at once, each followed by an event. The GPU runs
    // them back to back with no host round trip in between; the host then
    // waits on the events in order, only to report progress.
    const auto spp = static_cast<std::uint32_t>(config.samples_per_pixel);
    const auto per_launch = static_cast<std::uint32_t>(config.gpu_samples_per_launch);
    const auto launches = static_cast<int>((spp + per_launch - 1) / per_launch);
    timings.launches = launches;
    timings.samples_per_launch = config.gpu_samples_per_launch;

    CudaEvent start;
    std::vector<CudaEvent> done(static_cast<std::size_t>(launches));
    start.record();
    for (int i = 0; i < launches; ++i) {
        params.sample_begin = static_cast<std::uint32_t>(i) * per_launch;
        params.sample_end = std::min(spp, params.sample_begin + per_launch);
        if (persistent) {
            launch_megakernel_persistent(device_scene.view(), params, block_threads,
                                         persistent_blocks, accumulation.get(), ray_count.get(),
                                         next_tile.get());
        } else {
            launch_megakernel(device_scene.view(), params, block, accumulation.get(),
                              ray_count.get());
        }
        done[static_cast<std::size_t>(i)].record();
    }
    if (progress_callback) {
        progress_callback(0, launches);
    }
    for (int i = 0; i < launches; ++i) {
        done[static_cast<std::size_t>(i)].synchronize();
        if (progress_callback) {
            progress_callback(i + 1, launches);
        }
    }
    // Errors inside a kernel are reported by the next synchronizing call.
    CUDA_CHECK(cudaGetLastError());
    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start.get(), done.back().get()));
    timings.kernel_s = kernel_ms / 1000.0;

    const Stopwatch download_timer;
    // cudaMemcpy is synchronous: a host timer measures it.
    const std::vector<float4> sums = download(accumulation);
    const std::vector<unsigned long long> rays = download(ray_count);
    timings.download_s = download_timer.elapsed_seconds();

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
