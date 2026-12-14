#pragma once

// Only for .cu files: uses the CUDA runtime.

#include <cstddef>
#include <span>
#include <stdexcept>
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
// TODO(day 3): implement (cudaMemcpy host -> device). Remember that
// cudaMemcpy counts bytes, not elements.
template <typename T>
[[nodiscard]] DeviceBuffer<T> upload(std::span<const T> host) {
    (void)host;
    throw std::runtime_error("upload is not implemented yet");
}

// Copies a device array back into a new host vector (tests and debugging).
// TODO(day 3): implement (cudaMemcpy device -> host).
template <typename T>
[[nodiscard]] std::vector<T> download(const DeviceBuffer<T>& buffer) {
    (void)buffer;
    throw std::runtime_error("download is not implemented yet");
}

}  // namespace pathtracer
