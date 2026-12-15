#pragma once

// Only for .cu files: uses the CUDA runtime.

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "cuda/CudaCheck.h"

namespace pathtracer {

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

// Allocates a device array the size of `host` and copies `host` into it.
// Call as upload<T>(vector): T cannot be deduced through the vector -> span
// conversion.
template <typename T>
[[nodiscard]] DeviceBuffer<T> upload(std::span<const T> host) {
    static_assert(std::is_trivially_copyable_v<T>, "copied to the GPU as raw bytes");
    DeviceBuffer<T> buffer(host.size());
    // An empty array may have a null device pointer: skip the copy.
    if (!host.empty()) {
        // cudaMemcpy counts bytes, not elements.
        CUDA_CHECK(cudaMemcpy(buffer.get(), host.data(), buffer.bytes(),
                              cudaMemcpyHostToDevice));
    }
    return buffer;
}

// Copies a device array back into a new host vector (tests and debugging).
template <typename T>
[[nodiscard]] std::vector<T> download(const DeviceBuffer<T>& buffer) {
    static_assert(std::is_trivially_copyable_v<T>, "copied from the GPU as raw bytes");
    std::vector<T> host(buffer.count());
    if (!host.empty()) {
        CUDA_CHECK(cudaMemcpy(host.data(), buffer.get(), buffer.bytes(),
                              cudaMemcpyDeviceToHost));
    }
    return host;
}

}  // namespace pathtracer
