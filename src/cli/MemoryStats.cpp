#include "cli/MemoryStats.h"

#include <sys/resource.h>

#include <atomic>
#include <cstdlib>
#include <new>

namespace {

// Relaxed ordering is enough: these are statistics, not synchronization, and
// they stay correct once the renderer becomes multithreaded.
std::atomic<std::uint64_t> allocation_count{0};
std::atomic<std::uint64_t> allocated_bytes{0};

void* counted_allocate(std::size_t size) {
    allocation_count.fetch_add(1, std::memory_order_relaxed);
    allocated_bytes.fetch_add(size, std::memory_order_relaxed);
    if (void* memory = std::malloc(size == 0 ? 1 : size)) {
        return memory;
    }
    throw std::bad_alloc{};
}

}  // namespace

// Replacing these is sufficient: the standard library's nothrow forms call
// them. Aligned (std::align_val_t) allocations are not counted; this
// code base does not use over-aligned types.
void* operator new(std::size_t size) { return counted_allocate(size); }
void* operator new[](std::size_t size) { return counted_allocate(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }

namespace pathtracer::cli {

AllocationCounts allocation_counts() noexcept {
    return {allocation_count.load(std::memory_order_relaxed),
            allocated_bytes.load(std::memory_order_relaxed)};
}

std::uint64_t peak_resident_bytes() noexcept {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
    const auto peak = static_cast<std::uint64_t>(usage.ru_maxrss);
#ifdef __APPLE__
    return peak;  // macOS reports bytes
#else
    return peak * 1024;  // Linux reports kibibytes
#endif
}

double process_cpu_seconds() noexcept {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0.0;
    }
    const auto seconds = [](const timeval& time) {
        return static_cast<double>(time.tv_sec) + static_cast<double>(time.tv_usec) * 1e-6;
    };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

}  // namespace pathtracer::cli
