#pragma once

// Only for .cu files: includes the CUDA runtime header.

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

// Every CUDA runtime call returns a cudaError_t; ignoring it hides failures.
// CUDA_CHECK turns a failed call into a std::runtime_error naming the call,
// file and line, which main() reports like any other error.
//
// Kernel launches return nothing. Check them with
//   CUDA_CHECK(cudaGetLastError());        // launch errors (bad configuration)
// right after the launch. Errors while the kernel runs (an out-of-bounds write)
// show up at the next call that waits for the GPU, such as cudaMemcpy or
// cudaDeviceSynchronize.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t cuda_check_error_ = (call);                           \
        if (cuda_check_error_ != cudaSuccess) {                                 \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__   \
                                     + ":" + std::to_string(__LINE__) + ": "    \
                                     + #call + ": "                             \
                                     + cudaGetErrorString(cuda_check_error_));  \
        }                                                                       \
    } while (0)
