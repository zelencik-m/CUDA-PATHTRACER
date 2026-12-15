#pragma once

// PT_HD marks a function as callable from both CPU and GPU code.
//
// nvcc compiles a function for the CPU, the GPU or both depending on its
// qualifiers (__host__, __device__, __host__ __device__). g++ does not know
// those words, so shared headers use PT_HD, which is empty outside nvcc.
//
// Only put PT_HD on code that is valid on both: no std::vector, no exceptions,
// no virtual calls, no std:: math that has no device version. Integer and
// float arithmetic are fine.
#if defined(__CUDACC__)
#define PT_HD __host__ __device__
#else
#define PT_HD
#endif
