<div align="center">

# CUDA Path Tracer

A path tracer in C++20 with a multithreaded CPU backend and a CUDA backend. I wrote it to learn
performance engineering and CUDA, so every optimization is profiled, benchmarked and checked against a reference image.

<p>
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia" alt="CUDA 13.5">
  <img src="https://img.shields.io/badge/GPU-RTX%203070%20(sm__86)-555" alt="GPU">
  <img src="https://img.shields.io/badge/tests-18%20programs-brightgreen" alt="Tests">
</p>

<img src="images/hero.jpg" alt="Spheres, glass, mirrors and triangles rendered on the GPU" width="100%">

<sub>Rendered by the CUDA backend: 1920×1080, 2048 samples per pixel, 12 bounces, in 2.6 s.</sub>

</div>

---

## Highlights

- **13–57× faster on the GPU** than on all 16 threads of a Ryzen 7 5800X, and 160–600× faster than one thread, at 1920×1080.
- **CPU and GPU trace the same paths:** both backends use the same PCG32 code, so their ray counts agree within 0.2% and their images to an RMSE of 0.0003–0.0035.
- **Deterministic output:** the image is the same for any thread count, tile size or GPU batch size, and I checked every CPU optimization for bit-identical output.
- **Profiling:** `perf` and Instruments on the CPU, Nsight Compute on the GPU. 17 changes are measured below, including the ones that made things slower.
- **Benchmark tool:** `./bench` runs a fixed scene suite, records the machine, hashes the inputs, and only reports a speedup when it is larger than the run-to-run noise.

<p align="center">
<sub>~5,800 lines of C++/CUDA · ~3,600 lines of tests · ~2,100 lines of Python benchmark tooling</sub>
</p>

---

## Results

<p align="center">
  <img src="images/headline.svg" alt="Render time at 1080p on one CPU thread, 16 CPU threads and CUDA" width="100%">
</p>

| Scene (1920×1080) | Samples, bounces | CPU, 1 thread | CPU, 16 threads | CUDA | CUDA vs 16 threads |
|---|---|---:|---:|---:|---:|
| Spheres, mixed materials | 64, 8 | 30.3 s | 2.94 s | 0.109 s | **27×** |
| Emissive spheres | 32, 8 | 75.9 s | 7.24 s | 0.126 s | **57×** |
| Two bunnies, 288k triangles | 64, 8 | 84.3 s | 6.64 s | 0.518 s | **13×** |

<sub>Render phase, median of 5 runs after a warm-up, commit `1c6d5cb`. Ryzen 7 5800X, RTX 3070, Ubuntu 24.04,
g++ 12.4 `-O3`, CUDA 13.5. The CUDA render phase includes scene conversion, upload and download; the kernels alone take
0.067 / 0.084 / 0.453 s.</sub>

---

## Gallery

<table>
  <tr>
    <td width="50%"><img src="images/spheres_many.jpg" alt="Hundreds of spheres"></td>
    <td width="50%"><img src="images/teapot.jpg" alt="Utah teapot and mirror sphere"></td>
  </tr>
  <tr>
    <td align="center"><b>Spheres:</b> 474 diffuse, metal and glass spheres</td>
    <td align="center"><b>Utah teapot:</b> 15.7k triangles beside a mirror sphere</td>
  </tr>
  <tr>
    <td width="50%"><img src="images/bunnies.jpg" alt="Two glass Stanford bunnies"></td>
    <td width="50%"><img src="images/emissive.jpg" alt="Glass and metal spheres lit by emitters"></td>
  </tr>
  <tr>
    <td align="center"><b>Stanford bunnies:</b> 288k glass triangles, 17 s on the GPU</td>
    <td align="center"><b>Emitters only:</b> lit by glowing spheres, no sky</td>
  </tr>
</table>

---

## Architecture

<p align="center">
  <img src="images/architecture.svg" alt="Architecture: scene preparation on the CPU, then the CPU or CUDA backend, then output and measurement" width="100%">
</p>

The CPU loads the scene and builds the BVH once. Then the chosen backend renders the image, which is written
together with a JSON file of timings and counters.

---

## How it works

### Path tracing loop

<p align="center"><img src="images/path_loop.svg" alt="Path tracing loop: camera ray, closest hit, scatter, next ray, until the path ends" width="100%"></p>

Both backends run the loop iteratively, without recursion.

| Material | What happens at a hit |
|---|---|
| **Lambertian** | a new direction drawn from a cosine-weighted hemisphere |
| **Metal** | ideal mirror reflection |
| **Glass** | reflection or refraction, chosen at random with Schlick's Fresnel approximation |
| **Emitter** | adds its radiance times the path throughput, and the path ends |

### Geometry and BVH

- **Flat arrays:** spheres and triangles are stored in one array per type, without virtual calls. The BVH refers to them by `{kind, index}`.
- **Baldwin–Weber triangle test:** each triangle's inverse basis is precomputed, so the test is a few dot products and checks the distance first. Traversal reads only these coefficients. Vertices, normal and material are read once, for the closest hit.
- **Binned SAH builder:** 16 bins on the longest axis, at most 4 primitives per leaf. The top levels are built in parallel, and the result is identical to a serial build.

<p align="center"><img src="images/bvh_nodes.svg" alt="CPU 32-byte node, GPU 64-byte two-child node, and the 32-bit child reference" width="100%"></p>

### CPU and CUDA backends

| | CPU backend | CUDA backend |
|---|---|---|
| **Parallelism** | 16×16 tiles taken from one atomic counter | one thread per pixel, 8×16 blocks (a warp covers 8×4 pixels) |
| **Precision** | `double` | `float` |
| **BVH node** | 32 bytes, one box | 64 bytes, both children's boxes |
| **Scene data** | flat arrays | the same arrays as `float4`, uploaded once into RAII buffers |
| **Accumulation** | per-pixel sums in memory | `float4` sums that stay on the GPU until one download |
| **Timing** | a timer per phase | `cudaEvent`s around the kernels, CUDA start-up timed separately |

Random numbers come from one **PCG32 stream per camera sample**, seeded with `hash(seed, pixel, sample)` in a
`__host__ __device__` header that both backends share:

- **Scheduling doesn't matter:** a pixel's value only depends on the seed, so the image is the same for any thread count, tile size or batch size.
- **Same paths on both backends:** the GPU generates the same numbers in the same order as the CPU. This makes CPU-vs-GPU tests much stricter, because both backends trace the same paths.

### Floating-point precision on the GPU

- **Ray origin offset:** near the teapot's ground sphere (radius 100,000), consecutive floats are 0.008 apart, so a bounce ray can hit the surface it starts from. New ray origins are moved off the surface by a bound on the rounding error that scales with the primitive's size.
- **No FP64 in device code:** `-Xptxas=--warn-on-double-precision-use` found an FP64 slow path inside `sincosf`, so I replaced it with `sincospif`.

<p align="center">
  <img src="images/float_offset_ablation.jpg" alt="Rings of self-intersection without the origin offset" width="100%">
</p>
<p align="center"><sub><b>Left:</b> no origin offset. The rings are self-intersections; paths bounce 72% more often and the RMSE against
the CPU is 0.22 instead of 0.0016. <b>Middle:</b> offset, but the textbook sphere formula. <b>Right:</b> neither fix.</sub></p>

---

## Performance measurement

All numbers in this README were measured with `./bench` and the renderer's `--stats-json` output.

| What | How |
|---|---|
| **Phases** | The renderer times scene load, BVH build, GPU init, upload, kernels (`cudaEvent`s), download and output separately, plus the end-to-end process time. |
| **Counters** | Rays, Mrays/s, box and primitive tests per ray, CPU busy fraction, peak memory, and heap allocations while rendering, written with `--stats-json`. |
| **Protocol** | `release` build, one warm-up and then 5 runs, with medians and coefficient of variation. Small effects are measured in interleaved A/B rounds. |
| **Noise rule** | `./bench compare` reports a change as faster or slower only if the medians differ by at least 3% and the ranges of the runs don't overlap. Otherwise it reports "within noise". (Two runs of the same build differed by up to ~2%.) |
| **Correctness** | Every run checks that the image is deterministic and compares it to a CPU reference rendered with 16× the samples. A change that loses geometry or light shows up as an error. |
| **Inputs** | Suite cases are never edited, only added. Input files are hashed, and each result records the commit, compiler, flags, CPU and GPU. |
| **Profilers** | `perf` and Instruments for the CPU. Nsight Compute for warp stalls, instruction mix and cache traffic, plus a small script that maps stall samples to source lines. `compute-sanitizer` for memory errors. |

```text
$ ./bench compare readme-cpu16 readme-cuda
  case            A (s)   B (s)  speedup  A cv  B cv  Mrays/s A→B      verdict  image
  spheres-1080p  2.9373  0.1092   26.89×  7.2%  0.4%  89.2 → 2.4e+03   faster   rmse ×1.00, lowfreq ×1.00
  light-1080p    7.2443  0.1261   57.45×  7.9%  0.2%  80.6 → 4.63e+03  faster   rmse ×1.00, lowfreq ×1.00
  bunny-1080p    6.6437  0.5178   12.83×  2.0%  0.1%  42.2 → 542       faster   rmse ×1.00, lowfreq ×1.00
```

---

## Optimization log

For each change I profiled first, wrote down what I expected, changed one thing, measured it and checked the image.

| # | Change | Backend | Effect |
|---|---|---|---|
| 1 | Release build (`-O3`) | CPU | 4.9–11.4× |
| 2 | BVH, median split, nearer child first | CPU | 1.2–311× |
| 3 | PCG32 per sample instead of one `mt19937` | CPU | 0.99–1.04×, order-independent |
| 4 | Tile multithreading, dynamic scheduling | CPU | 6.3–8.1× (10 threads) |
| 5 | Inline `Vec3` / `Ray` | CPU | 1.09–1.39× |
| 6 | Binned SAH builder | CPU | 1.7–2.6× fewer box tests |
| 7 | Flat arrays, forced inlining | CPU | 1.04–1.08× |
| 8 | Hit record only for the final hit | CPU | ≈0.975× |
| 9 | Baldwin–Weber triangle test | CPU | 1.01–1.07× |
| 10 | 32-byte float BVH nodes | CPU | 0.97–1.02× |
| 11 | Fast OBJ parser, parallel BVH build | CPU | 3.0× end to end (bunny) |
| 12 | First CUDA port (megakernel) | GPU | 10–48× vs 16 threads |
| 13 | Block shape 8×16 | GPU | 1.01–1.03× |
| 14 | Register cap (48) | GPU | 0.97–0.99×, not adopted |
| 15 | 64-byte two-child BVH nodes | GPU | **1.22–1.28×** |
| 16 | Read-only loads (`__ldg`) | GPU | 1.00×, not adopted |
| 17 | Persistent threads | GPU | 0.99–1.03×, not adopted |

### CPU optimizations

<sub>Apple M1 Pro (8 performance + 2 efficiency cores), AppleClang 17. Every speedup is relative to the build before it.
Images stayed bit-identical, except after the RNG change, which kept the same noise level.</sub>

<p align="center"><img src="images/cpu_big_wins.svg" alt="CPU: largest speedups" width="100%"></p>

#### BVH (up to 311×)

> **Bottleneck:** 92–99% of the time was spent in intersection tests, because every ray was tested against every primitive.
>
> **Change:** a median-split BVH, traversed nearer child first.
>
> **Result:** 5–16 primitive tests per ray instead of all of them. The bigger the scene, the bigger the speedup.

<p align="center"><img src="images/bvh_scaling.svg" alt="BVH speedup grows with scene size" width="100%"></p>

#### Multithreading (6.3–8.1× on 10 threads)

> **Bottleneck:** only one core was used, and the single random-number generator made pixel values depend on render order.
>
> **Change:** PCG32 seeded per sample, then 16×16 tiles taken from one atomic counter.
>
> **Result:** 84–97% efficiency up to the 8 performance cores, with bit-identical images. I also tried 64-pixel tiles
> (19–57% slower) and a static split of the image (7–59% slower).

<p align="center"><img src="images/thread_scaling.svg" alt="Thread scaling" width="100%"></p>

#### Cheaper rays (1.35–2.62× on one thread)

> **Bottleneck:** the profile showed `Vec3` helpers that weren't inlined at 25–37% self time, and a virtual call for every primitive test.
>
> **Change:** five separate steps, each measured on its own: inline math, a binned SAH builder, flat arrays,
> the Baldwin–Weber triangle test and 32-byte float BVH nodes.
>
> **Result:** inlining helped the most. Flat arrays only helped after I forced the compiler to inline the intersection tests; at first it kept the call.

<p align="center"><img src="images/cpu_per_ray.svg" alt="CPU: cheaper rays" width="100%"></p>

#### Scene setup (3.0× end to end on the bunny)

> **Bottleneck:** with rendering multithreaded, the serial OBJ loading and BVH build took most of the bunny's run time.
>
> **Change:** a `string_view`-based OBJ parser (2 million fewer allocations), parsing each OBJ file only once, and building the top of the BVH in parallel.
>
> **Result:** load 0.39 → 0.06 s and BVH build 0.19 → 0.05 s, with a bit-identical tree.

### GPU optimizations

<sub>RTX 3070, CUDA 13.5. Kernel time from `cudaEvent`s, with before and after builds alternated. After the port,
every change kept the image bit-identical.</sub>

<p align="center"><img src="images/gpu_optimizations.svg" alt="Megakernel experiments" width="100%"></p>

#### First CUDA version (10–48× faster than 16 CPU threads)

> **Design:** one megakernel, one thread per pixel, iterative bounces, and the CPU's BVH uploaded as flat arrays.
>
> **Result:** 24–48× on the sphere scenes, but only 10× on the bunny. The sphere scenes have 21–41 BVH nodes that fit in L1,
> while the bunny has 337k nodes (13 MB).

#### Profiling the megakernel (Nsight Compute)

> **Finding:** the bunny is latency-bound on the dependent loads in BVH traversal (stack entry, then the node, then the
> children's bounds). Because of divergence, only 5.6 of 32 lanes are active per warp instruction on average.
>
> **Conclusion:** the inner-node step takes 63–68% of the samples, so I worked on the traversal data layout and left shading alone.

#### 64-byte BVH nodes (1.22–1.28×)

> **Bottleneck:** with the old 32-byte node, the compiler selected an address for every box plane and issued 12 scalar loads per node.
>
> **Change:** each node stores the bounds of both children (Aila & Laine 2009) and is loaded as four `float4`s, so the selects happen in registers.
>
> **Result:** 64% fewer load instructions and 25% fewer instructions overall. Memory traffic stayed almost the same.

<p align="center"><img src="images/node_layout.svg" alt="64-byte BVH nodes: Nsight Compute counters" width="100%"></p>

#### Higher occupancy (no gain)

> **Hypothesis:** more resident warps would hide more of the load latency.
>
> **Change:** a 48-register cap (achieved occupancy 64.5% → 72.2%), and persistent threads (→ 74.2%).
>
> **Result:** the bunny got 3.5% slower with the cap and didn't change with persistent threads. The number of warps ready
> to issue barely moved: each extra warp also brings its traversal stack into the caches, so the L2 hit rate dropped
> (79.8% → 76.7% with the cap) and the loads got slower.

---

## Testing

| Area | Tests |
|---|---|
| Math & geometry | `Vec3`, `Ray`, `Camera`, `Sphere`, `Triangle` (vs Möller–Trumbore), `Aabb` |
| Acceleration | `Bvh` (BVH vs brute force, parallel build identical to serial) |
| Scenes | `Mesh`, `ObjLoader`, `Scene`, `SceneLoader` |
| Rendering | `Sampler`, `PathIntegrator`, `Renderer`, `Image` |
| CUDA | `CudaRng` (bit-identical to the CPU), `CudaScene` (GPU BVH vs CPU BVH), `CudaRender` (every scene: ray counts within 0.2%, RMSE < 0.01) |

`compute-sanitizer` memcheck and initcheck report 0 errors, and a ThreadSanitizer preset covers the threaded code.

```bash
ctest --preset debug             # CPU tests
ctest --preset cuda-debug        # all 18, including the CUDA tests
```

---

## Getting started

**Requirements:** CMake 3.21+, a C++20 compiler and Boost.JSON 1.75+. The CUDA backend also needs the CUDA toolkit
(Linux; the presets target sm_86, so pass `-DCMAKE_CUDA_ARCHITECTURES=...` for other GPUs).

```bash
# Ubuntu:  sudo apt install build-essential cmake libboost-all-dev
# macOS:   brew install cmake boost          (CPU backend only)

cmake --preset cuda-release && cmake --build --preset cuda-release
./build/cuda-release/pathtracer --backend cuda --scene scenes/light.json \
    -w 1920 --height 1080 --samples-per-pixel 1024 -o light.ppm

./build/cuda-release/pathtracer --backend cpu --threads 16 -o default.ppm   # same scene, CPU backend
./bench reference && ./bench run baseline                                   # benchmark suite
```

The bunny scenes need a Stanford bunny OBJ in `assets/bunny.obj` (13.7 MB, not in the repository).
Run `pathtracer --help` for every option.

<details>
<summary><b>Scene format</b></summary>

```json
{
  "camera": {"position": [3, 1.6, 2.8], "target": [0, 0, -1.5], "up": [0, 1, 0], "vertical_fov_degrees": 42},
  "materials": {
    "ground": {"type": "lambertian", "albedo": [0.55, 0.58, 0.62]},
    "mirror": {"type": "metal", "reflectance": [0.92, 0.92, 0.92]},
    "glass":  {"type": "dielectric", "index_of_refraction": 1.5},
    "light":  {"type": "emission", "radiance": [24, 16, 8]}
  },
  "objects": [
    {"type": "sphere", "center": [0, -100.5, -1.5], "radius": 100, "material": "ground"},
    {"type": "triangle", "a": [-1, 0, -2], "b": [1, 0, -2], "c": [0, 1, -2], "material": "mirror"},
    {"type": "obj", "path": "../assets/bunny.obj", "position": [0, 0, -3], "material": "glass"}
  ]
}
```

</details>

---

## Project layout

```
.
├── src/
│   ├── math/              Vec3, forced-inline helpers
│   ├── geometry/          rays, spheres, triangles (Baldwin–Weber), AABBs, OBJ loader
│   ├── accel/             binned SAH BVH: builder and traversal
│   ├── materials/         Lambertian, metal, dielectric, emission
│   ├── rendering/         camera, PCG32 sampler, path integrator, tile renderer, stats
│   ├── scene/             flat scene storage, JSON loader
│   ├── cuda/              GPU scene format, upload, megakernel, CUDA renderer
│   ├── image/             accumulation, gamma, PPM output
│   └── cli/               options, progress bar, memory stats
├── tests/                 18 test programs, including CPU-vs-GPU comparisons
├── scenes/                JSON scenes used by the benchmark suite
├── benchmarks/
│   ├── suite.json         fixed benchmark cases
│   └── results/           every recorded benchmark result (JSON)
├── tools/
│   ├── bench.py           ./bench: run, compare, scale, profile, reference
│   ├── ncu_source_stalls.py    Nsight Compute stalls per source line
│   └── make_readme_figures.py  the charts and diagram in this README
└── CMakePresets.json      release, profile, debug, tsan, cuda-release, cuda-debug
```

---

## Design decisions and lessons learned

- **Check that the optimization actually happened.** Flat arrays first measured 0.975–1.012×, and it looked like virtual calls had never been the problem. The disassembly showed that the compiler hadn't inlined the intersection tests. After forcing it, the change gave 1.04–1.08×.
- **More warps didn't help a latency-bound kernel.** Raising occupancy made the cache working set bigger and every warp slower. Removing one level of dependent loads gave 1.22–1.28×.
- **Vector loads alone weren't enough.** Loading the old node as two `float4`s made the sphere scenes faster, but the bunny 6% slower. Only the new node layout helped both.
- **Sharing the RNG made the GPU tests precise.** Because both backends draw the same random numbers, the CUDA tests can require ray counts within 0.2% of the CPU instead of just similar-looking images.
- **I kept one change that was slower.** Building the hit record only after traversal cost 2.5% on the CPU, but the GPU needs that layout, because live state per thread costs registers.

## Limitations and future work

- **No explicit light sampling yet,** so small lights are noisy. Next-event estimation with MIS is the next step. It should be judged by the time needed to reach the same image quality.
- **Wavefront path tracing** might reduce divergence on the bunny. I haven't tried it yet, and it isn't guaranteed to be faster.
- **The BVH is built on the CPU.** There is no GPU builder (LBVH) yet.
- **Flat shading only:** no textures or vertex normals.
- **CPU and GPU images aren't bit-identical:** the CPU uses `double` and the GPU `float`, so the images only match within a small RMSE.
