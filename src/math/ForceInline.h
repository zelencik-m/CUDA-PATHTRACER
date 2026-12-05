#pragma once

// For small functions on the hottest path (primitive tests inside BVH
// traversal). `inline` alone is only a hint: clang's cost model declined to
// inline the tests into Bvh::intersect (note 007). In CUDA code this would be
// __forceinline__.
#if defined(__GNUC__) || defined(__clang__)
#define PATHTRACER_FORCE_INLINE inline __attribute__((always_inline))
#else
#define PATHTRACER_FORCE_INLINE inline
#endif
