#include "cuda/CudaRenderer.h"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cuda/CudaCheck.h"

namespace pathtracer {
namespace {

// DeviceBuffer<T> — owns one cudaMalloc'd array of `count` elements.
// The pointer is a GPU address: pass it to kernels or cudaMemcpy, never
// dereference it on the host. Move-only, like std::unique_ptr.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        CUDA_CHECK(cudaMalloc(&ptr_, bytes()));
    }

    // No CUDA_CHECK: a destructor must not throw. cudaFree(nullptr) is a no-op,
    // so a moved-from buffer is safe to destroy.
    ~DeviceBuffer() { (void)cudaFree(ptr_); }

    // Two owners of one pointer would free it twice.
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Moving transfers ownership and leaves the source empty (nullptr, 0).
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            (void)cudaFree(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    [[nodiscard]] T* get() const { return ptr_; }
    [[nodiscard]] std::size_t count() const { return count_; }
    [[nodiscard]] std::size_t bytes() const { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

// Test gradient, one thread per pixel: red grows with x, green with y.
// The grid is rounded up to whole blocks, so threads past the image edge
// return without writing. Consecutive x are adjacent in memory, so each
// warp's stores coalesce. Float literals (0.5f) keep the math single-precision.
__global__ void gradient_kernel(float4* pixels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float r = (x + 0.5f) / width;
    const float g = (y + 0.5f) / height;
    pixels[y * width + x] = make_float4(r, g, 0.0f, 1.0f);
}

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

Image render_cuda(const Scene& /*scene*/, const RenderConfig& config) {
    const int width = config.width;
    const int height = config.height;

    // a. One float4 per pixel, in GPU memory.
    DeviceBuffer<float4> pixels(static_cast<std::size_t>(width) * height);

    // b. 16x16 = 256 threads per block; round the grid up to cover the image.
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    // c. Launch. This returns immediately; the kernel runs in the background.
    gradient_kernel<<<grid, block>>>(pixels.get(), width, height);
    CUDA_CHECK(cudaGetLastError());

    // d. Copy back. cudaMemcpy waits for the kernel to finish first.
    std::vector<float4> host(pixels.count());
    CUDA_CHECK(cudaMemcpy(host.data(), pixels.get(), pixels.bytes(), cudaMemcpyDeviceToHost));

    // e. Convert to the renderer's Image.
    Image image(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float4& p = host[static_cast<std::size_t>(y) * width + x];
            image.set_pixel(x, y, Color{p.x, p.y, p.z});
        }
    }
    return image;
}

}  // namespace pathtracer
