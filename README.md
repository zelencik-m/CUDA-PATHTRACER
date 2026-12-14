# CUDA Path Tracer

An incremental C++ path tracer built as a performance-engineering and CUDA
learning project.

## Build

The build requires CMake 3.21+, a C++20 compiler, and Boost.JSON (Boost 1.75+).
Builds are defined as presets in `CMakePresets.json`:

| preset    | directory       | purpose                                                   |
|-----------|-----------------|-----------------------------------------------------------|
| `debug`   | `build/debug`   | tests, with assertions enabled                            |
| `release` | `build/release` | normal runs and **all benchmark numbers** (`-O3`)         |
| `profile` | `build/profile` | profilers: release optimization plus symbols and frame pointers |
| `tsan`    | `build/tsan`    | tests under ThreadSanitizer                               |
| `cuda-debug`, `cuda-release` | `build/cuda-*` | as `debug`/`release`, plus the CUDA backend (Linux only) |

```sh
cmake --preset release
cmake --build --preset release
```

Always benchmark the `release` (or `profile`) build. A plain `cmake -S . -B build`
has no build type, so it compiles without any optimization flags.

### Platforms

The CPU renderer builds and runs on macOS and Linux from the same sources.
CUDA is optional: `PATHTRACER_CUDA` is `OFF` unless a `cuda-*` preset turns it on.
The CUDA backend is not implemented yet, so for now `--backend cuda` exits with an error.

- **macOS:** `brew install cmake boost`. Profiling uses Instruments (`xctrace`) or
  `sample`.
- **Linux (Ubuntu 24.04):** `sudo apt install build-essential cmake libboost-all-dev`.
  Profiling uses `perf` (`sudo apt install linux-tools-generic`), which most
  distributions block for normal users; allow it with
  `sudo sysctl kernel.perf_event_paranoid=1`.
  The `tsan` tests abort with "unexpected memory mapping" because Ubuntu's kernel
  randomizes addresses more than GCC 12's ThreadSanitizer supports; run them with
  address randomization off: `setarch -R ctest --preset tsan`.
- **CUDA (Linux):** install the CUDA toolkit; the presets expect `nvcc` at
  `/usr/local/cuda/bin/nvcc` and target compute capability 8.6 (RTX 30xx). For other
  locations or GPUs, configure with `-DCMAKE_CUDA_COMPILER=...` or
  `-DCMAKE_CUDA_ARCHITECTURES=...`.

```sh
cmake --preset cuda-release
cmake --build --preset cuda-release
./build/cuda-release/pathtracer --backend cpu
```

`mesh-bunny` needs `assets/bunny.obj`, which is not in git: copy it to each machine.

Images from different machines can differ in the last bits: Apple clang fuses
multiply-adds by default and x86-64 GCC does not. Render `./bench reference` once on
each machine, and compare timings only between results from the same machine.
`./bench` records the host, CPU and GPU in every result, and `./bench compare` warns
when the CPUs differ.

## Run

Configure, build, and run the renderer with one command:

```sh
./run.sh
```

Renderer options can be passed through the script:

```sh
./run.sh --width 800 --height 450 --samples-per-pixel 100 \
  --max-bounces 10 --output image.ppm
```

The renderer uses all CPU cores by default. It splits the image into tiles
(16×16 pixels by default) that the worker threads take one at a time. Every
camera sample has its own random sequence, so the image is bit-identical for
any `--threads` and `--tile-size`; they change only the speed:

```sh
./run.sh --threads 1          # single-threaded
./run.sh --threads 4 --tile-size 32
```

Scenes are loaded from JSON. The default scene is `scenes/default.json`; choose
another file with `--scene`:

```sh
./run.sh --scene scenes/default.json --width 800 --height 450 \
  --samples-per-pixel 100 --output image.ppm
```

Scene files define the camera, named materials, and geometry. Supported
materials are `lambertian` (`albedo`), `metal` (`reflectance`), `dielectric`
(`index_of_refraction`), and `emission` (`radiance`). Objects can be spheres, standalone triangles, inline
indexed meshes, or OBJ meshes. Inline mesh faces use zero-based vertex indices.
OBJ paths are relative to the JSON file, so a scene can be run from any current
directory. Refer to `scenes/default.json` for a complete example. Material
albedo and reflectance must have channels in `[0, 1]`, and dielectric IOR must be positive.

An emission material makes any supported geometry a light source:

```json
"light": {"type": "emission", "radiance": [6.0, 4.0, 2.0]}
```

Add this entry to `materials` and assign `"material": "light"` to an object.
Radiance is linear RGB with finite, non-negative channels; values above 1 are
allowed. Emitters shine equally from both sides and do not scatter incoming
rays. Camera rays and scattered paths that hit them receive their radiance,
weighted by the path's accumulated throughput, including after the last allowed
bounce. Lighting currently relies on paths hitting an emitter by chance, so
small lights can be noisy. Explicit light sampling is not implemented yet.

The default scene is self-contained. `scenes/bunny.json` reproduces the previous
scene including the bunny; it requires your local `assets/bunny.obj`, which is
not included in Git. An OBJ entry in the `objects` array looks like this:

```json
{"type": "obj", "path": "../assets/bunny.obj", "material": "violet"}
```

Here `violet` refers to a name in the scene's `materials` object. Inline mesh
indices must be JSON integers, not fractional numbers or quoted strings.

Every object type accepts an optional `"position": [x, y, z]` translation.
It defaults to `[0, 0, 0]`, preserving existing scenes. The offset is added to
the sphere's `center`, the triangle's `a`/`b`/`c`, or every inline/OBJ mesh vertex.
It does not automatically center a model: OBJ coordinates remain relative to
the origin used when exporting the file. Each component must be a finite number.

For example, these entries in the `objects` array place geometry using offsets
(with `violet` defined in `materials`):

```json
[
  {"type": "sphere", "center": [0, 0, 0], "radius": 0.5, "position": [2, 0, -3], "material": "violet"},
  {"type": "triangle", "a": [-1, 0, 0], "b": [1, 0, 0], "c": [0, 1, 0], "position": [-2, 0, -3], "material": "violet"},
  {"type": "mesh", "vertices": [[-1, 0, 0], [1, 0, 0], [0, 1, 0]], "faces": [[0, 1, 2]], "position": [0, 0, -4], "material": "violet"},
  {"type": "obj", "path": "../assets/bunny.obj", "position": [0, 1, -3], "material": "violet"}
]
```

Translation is applied once when loading the scene, so intersection code needs
no extra per-ray transformations.

Render settings such as resolution, samples, bounce limit, seed, and output path
remain command-line options. Camera position, target, up vector, and vertical
field of view come from the scene file. Run `./run.sh --help` to see all
options. The renderer follows diffuse paths through the scene using
cosine-weighted Lambertian scattering. Samples are accumulated in linear color,
then gamma-corrected when the PPM is written.

Position and target must be distinct; up must be nonzero and not parallel to
the viewing direction.


## Triangles

Add a flat-shaded triangle using three vertices and an existing scene material:

```cpp
scene.add_triangle(
    pathtracer::Point3{-1.0, 0.0, -2.0},
    pathtracer::Point3{1.0, 0.0, -2.0},
    pathtracer::Point3{0.0, 1.0, -2.0}, material_id);
```

The intersection uses the coordinate-transformation test of Baldwin and Weber
(JCGT 2016). With `e1 = B - A` and `e2 = C - A`, every point can be written as
`P = A + b1*e1 + b2*e2 + s*X`, where `X` is the coordinate axis along the
largest component of the normal. When a triangle is added, the scene inverts
that 3×3 basis once and stores the result with its translation as twelve
numbers (`TriangleTransform`). A test then needs only dot products:

```text
s(P) = r2 · P + o2          (zero on the triangle's plane)
t    = -s(O) / (r2 · D)     (reject if outside [t_min, t_max))
H    = O + t*D
b1   = r0 · H + o0,  b2 = r1 · H + o1
hit  if b1 >= 0, b2 >= 0, b1 + b2 <= 1
```

`t` comes first, so a triangle beyond the closest hit so far is rejected before
the barycentric coordinates are computed. Rays parallel to the plane and zero
directions give an infinite or NaN `t` and miss. Both sides of the triangle are
hit. Directions need not be normalized. Very shallow angles can still amplify
rounding error. Compared with Möller–Trumbore on the vertices (kept in the unit
tests as a reference), it measured 1–6% faster overall, for 96 extra bytes per
triangle.

The unit normal is `normalize(cross(e1, e2))`, stored in the `Triangle` with
the vertices and material, so vertex winding defines the front side. It is
passed to `set_face_normal`, which orients the recorded normal against the
incoming ray. Zero-area triangles (collinear or repeated vertices)
throw `std::invalid_argument` when added. Edges and vertices are included;
this basic floating-point implementation does not guarantee watertight shared
edges for arbitrary geometry. At an exact distance tie the first primitive
tested wins: brute force tests all spheres, then all triangles, each in
insertion order; the BVH tests them in tree order.

The scene stores geometry as plain data in one flat array per primitive kind
(`Sphere`, `Triangle`), with no virtual calls. Triangles have a second, parallel
array of `TriangleTransform`s: traversal reads only those, and the `Triangle`
records are read for BVH bounds and once per ray for the hit point, normal and
material. The BVH refers to a primitive by kind and index and dispatches with a
`switch`. The primitive tests are marked always-inline, because clang's cost
model declined to inline them into the traversal loop on its own. The same
arrays can be copied to a GPU as they are.

## Indexed triangle meshes

A `Mesh` is a vertex array plus faces that refer to three vertex indices.
`Scene::add_mesh` checks indices, finite coordinates, and nonzero face area,
then copies every face into the triangle array as a self-contained `Triangle`
(three vertices, flat normal, material). All faces of one mesh use the same
material. The index buffer is not kept: traversal reads one triangle record
instead of following indices, at the cost of storing shared vertices several
times.

### Loading OBJ files

`load_obj` reads vertex positions and polygon faces into a `Mesh`:

```cpp
#include "geometry/ObjLoader.h"

const pathtracer::Mesh mesh = pathtracer::load_obj("assets/model.obj");
scene.add_mesh(mesh, material_id);
```

The loader supports positive and negative vertex indices, the common `v`,
`v/vt`, `v//vn`, and `v/vt/vn` face forms, and fan triangulation for planar
convex polygons. Texture coordinates, normals, groups, and material assignments
are ignored because a mesh stores positions and one material for the
whole mesh. Concave and non-planar polygons are rejected so fan triangulation
cannot silently change their shape. Malformed geometry raises
`std::invalid_argument` (degenerate triangles when the mesh is added to the
scene); file open/read failures raise `std::runtime_error`.
OBJ paths are resolved relative to the JSON scene file.

```cpp
scene.add_mesh(pathtracer::Mesh{
    .vertices = {pathtracer::Point3{-1.0, 0.0, -2.0},
                 pathtracer::Point3{1.0, 0.0, -2.0},
                 pathtracer::Point3{0.0, 1.0, -2.0}},
    .faces = {{0, 1, 2}}}, material_id);
```

## Test

Use the Debug preset so the assertion-based correctness checks are active:

```sh
./bench test
```

This runs `cmake --preset debug`, `cmake --build --preset debug` and `ctest --preset debug`.

## Benchmarking and profiling

The renderer can report its own timings and work counters:

```sh
./build/release/pathtracer --quiet --stats-json stats.json
```

`stats.json` holds the time spent in scene loading, rendering and image output,
the number of rays traced, and the resulting Mrays/s. It also records the
thread count and the CPU time used while rendering; `cpu_busy` =
CPU time / (render time × threads) shows how much of the time the workers were
actually running.

`./bench` runs the fixed workloads in `benchmarks/suite.json` several times. It
records the statistics and the machine/build environment, and checks each
image against a reference:

```sh
./bench test               # unit tests (Debug build)
./bench reference          # once: reference images for correctness checks
./bench run baseline       # benchmark and save the result as "baseline"
./bench run my-change      # after committing a change
./bench compare baseline   # baseline vs newest: speedup + correctness table
./bench profile            # where the time goes (Instruments/sample on macOS, perf on Linux)
./bench list               # saved results and their labels
```

`./bench run` uses all cores. Pass `--threads 1` for single-threaded
experiments; `./bench profile` is single-threaded unless given `--threads N`.

`./bench scale [CASE ...]` measures speedup against thread count (default
1 2 4 6 8 12 and the last two logical CPUs: 1 2 4 6 8 9 10 on a 10-core
machine). It prints one table per case with speedup, efficiency
(speedup / threads), `cpu_busy`, end-to-end speedup, and whether each image is
identical to the 1-thread image. Results go to `benchmarks/results/scaling/`;
`--markdown` prints tables for experiment notes.

The `mesh-bunny` case needs `assets/bunny.obj`, which is not in Git (13.7 MB):
a Stanford bunny OBJ with 144,046 triangles, placed twice in
`scenes/bench_bunny.json`. The benchmark hashes every input file, so results
made with a different bunny file are reported as a different workload and are
not compared.

See [docs/benchmarking.md](docs/benchmarking.md) for the methodology and
[docs/profiling.md](docs/profiling.md) for reading profiles. Each optimization
is written up in [docs/experiments/](docs/experiments/).
