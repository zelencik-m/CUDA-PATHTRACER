# Project goals and implementation path

## Context

This is a learning project: build a path tracer in C++, optimize it on the CPU,
then implement and optimize a CUDA backend.

The author is a first-year computer science master's student, is already familiar
with C++, and has no prior CUDA experience. They have completed an OS kernel in
Rust and intend to build a smaller PyTorch-like library with a CUDA backend after
this project.

The primary goals are to learn performance engineering, profiling, parallel
programming, and CUDA. A secondary goal is a finished supporting resume project
for internship or part-time applications, with reproducible performance results
and clear technical explanations.

## Scope and schedule

- Target completion: 1–3 months.
- Working plan: approximately 8–12 weeks at 10–15 hours per week. This time
  commitment is a planning assumption, not a confirmed constraint.
- Build an offline command-line renderer in C++ with CPU and CUDA backends.
- Keep rendering features small enough to leave substantial time for CUDA.
- Time-box CPU optimization to approximately two weeks; do not wait for a
  perfectly optimized CPU renderer before starting the GPU implementation.
- Confirm available NVIDIA GPU hardware and development environment before
  making hardware-specific CUDA decisions. Do not assume the local machine can
  execute CUDA.

## How to assist with this project

- Treat this as a learning project. Explain the purpose and relevant tradeoffs
  of changes, especially unfamiliar CUDA concepts.
- Follow the user's requested scope. The roadmap is context, not authorization
  to implement every milestone at once.
- Prefer small, understandable steps that leave the renderer working.
- Preserve a usable correctness reference and reproducible baseline as optimized
  implementations are introduced.
- Favor simple architecture and direct code over elaborate abstraction layers.
- Let profiling guide optimization. Do not claim an improvement without measured
  evidence; record unsuccessful experiments when they teach something useful.
- Share scene definitions and rendering parameters between backends. Share small
  routines where convenient without forcing identical CPU and GPU architecture.
- Use existing libraries for peripheral tasks such as mesh loading when useful.
- Keep optional features optional. If time becomes tight, prioritize a working
  CUDA backend and the final performance report.

## Milestones

### 1. First image — approximately 1 week

Build the basic ray-to-pixel pipeline.

Features:
- Vector math, rays, and a perspective camera.
- Ray–sphere intersections.
- Surface normals displayed as colors.
- Background gradient.
- Image output; PPM is sufficient initially.
- Configurable image resolution.

Completion criterion: render several spheres correctly from different camera
positions.

Resource: [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html).

### 2. Basic path tracer — approximately 1–2 weeks

Implement light transport while keeping the renderer single-threaded and simple.

Features:
- Multiple samples per pixel.
- Diffuse, ideal mirror, and glass materials.
- Emissive objects.
- Multiple bounces with a configurable depth limit.
- Random-number generation with a configurable seed.
- Linear color accumulation and output gamma correction.
- A few hardcoded example scenes.

Completion criterion: render diffuse, reflective, and transparent objects, with
noise decreasing as the sample count increases. Keep this implementation usable
as a correctness reference.

### 3. Geometry and acceleration — approximately 1–2 weeks

Support mesh scenes and reduce intersection work.

Features:
- Triangle intersections.
- Basic mesh loading using an existing library.
- Axis-aligned bounding-box intersections.
- A bounding volume hierarchy (BVH), initially using median splits.
- Explicit area-light sampling for diffuse surfaces.
- Focused correctness checks for intersections and agreement between BVH and
  brute-force traversal.

Use a consistent light-transport estimator: direct-light sampling and paths that
hit emitters must not double-count illumination. Multiple importance sampling is
an optional later extension.

Completion criterion: render a mesh scene correctly and demonstrate BVH speedup
on a larger scene without changing intersection results.

Resources:
- Selected chapters of [Ray Tracing: The Next Week](https://raytracing.github.io/books/RayTracingTheNextWeek.html).
- Light-sampling material in [Ray Tracing: The Rest of Your Life](https://raytracing.github.io/books/RayTracingTheRestOfYourLife.html).

### 4. CPU optimization — approximately 2 weeks

Learn to identify bottlenecks and evaluate improvements.

Features and experiments:
- Repeatable benchmark commands with fixed scenes and settings.
- Separate scene preparation and rendering timings.
- Profiling of the single-threaded baseline.
- Tile-based multithreading with independent random-number state.
- Contiguous BVH and geometry storage where beneficial.
- One deeper experiment: a better BVH builder, such as binned surface-area
  heuristics, or SIMD in a measured hotspot.

Completion criterion: explain two or three changes using before/after results,
and measure scaling with thread count. Proceed to CUDA when the time box ends.

### 5. CUDA fundamentals and first GPU renderer — approximately 1–2 weeks

Learn CUDA mechanics, then port the existing renderer.

Learning exercises:
- Vector addition: allocation, transfers, indexing, and kernel launches.
- Parallel reduction: synchronization and shared memory.

Renderer features:
- CUDA build support, error checking, and correct asynchronous-work timing.
- Explicit device allocation and host/device transfers.
- CPU-built BVH uploaded as flat arrays.
- One GPU thread per pixel as the initial execution model.
- Iterative path-bounce loop.
- Per-thread or per-path random-number state.
- GPU image accumulation and image transfer back to the CPU for saving.

Completion criterion: CPU and CUDA render the same scenes with comparable
results. Pixel-identical output is not required when random sequences or
floating-point behavior differ.

### 6. GPU optimization — approximately 1–2 weeks

Use profiling to understand and improve the CUDA implementation.

Experiments:
- Compare thread-block sizes.
- Inspect register pressure and spills.
- Investigate traversal and random-number generation costs.
- Evaluate geometry and BVH memory layouts when supported by profiling evidence.
- Keep scene data and accumulation on the GPU across rendering work.
- Measure kernel execution and end-to-end application time separately.

Use Nsight Systems for application-level execution and Nsight Compute for kernel
analysis. Optimize elapsed time rather than treating occupancy as an objective.

Completion criterion: document two or three GPU experiments, including the
reasoning behind improvements and regressions.

Optional stretch: wavefront rendering with separate kernels and queues. Attempt
this only after the basic GPU renderer is complete; do not assume it is faster.

Resources:
- [Nsight Compute getting started](https://developer.nvidia.com/tools-overview/nsight-compute/get-started).
- [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).

### 7. Polish and publish — approximately 1 week

Make the project reproducible and easy to discuss in interviews.

Deliverables:
- Clear build and run instructions.
- Three fixed benchmark scenes: small/simple, geometry-heavy, and mixed-material.
- Single-threaded CPU, multithreaded CPU, and CUDA comparisons.
- Recorded hardware, compiler settings, resolution, sample count, and bounce limit.
- A short performance report with a few plots.
- Rendered images in the README.
- Concise architecture, tradeoff, and limitation notes.

Completion criterion: another developer can reproduce the measurements, and the
author can explain the principal optimization decisions.

## Measurement and correctness rules

- Benchmark optimized builds, repeat runs, and report the timing methodology.
- Expose scene, backend, resolution, sample count, bounce limit, seed, and output
  path through a small command-line interface as the project develops.
- Compare equivalent workloads when reporting execution speedups.
- Evaluate sampling improvements by time to comparable image quality, separately
  from execution improvements at fixed rendering settings.
- Separate scene loading/building, device upload, rendering, and output timings
  where relevant. Include end-to-end time alongside GPU kernel measurements.
- Check correctness after optimization; missing geometry or light paths must not
  be mistaken for a speedup.
- Record each substantial experiment as: bottleneck, hypothesis, change,
  measurement, correctness check, and conclusion.

## Deferred scope

Do not prioritize a GUI, scene editor, animation, volumes, denoising, advanced
materials, or a large texture system. These can be revisited after the learning
and performance deliverables are complete.

For a compressed one-month version, retain spheres, a basic BVH, CPU threading,
a working CUDA port, one measured GPU optimization, and a concise report. Cut
mesh support and optional experiments before sacrificing the CUDA phase.
