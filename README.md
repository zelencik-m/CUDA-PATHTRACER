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

```sh
cmake --preset release
cmake --build --preset release
```

Always benchmark the `release` (or `profile`) build. A plain `cmake -S . -B build`
has no build type, so it compiles without any optimization flags.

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
scene.add_hittable(pathtracer::Triangle{
    pathtracer::Point3{-1.0, 0.0, -2.0},
    pathtracer::Point3{1.0, 0.0, -2.0},
    pathtracer::Point3{0.0, 1.0, -2.0}, material_id});
```

The intersection uses the edge-based Möller–Trumbore algorithm. Write
`e1 = B - A`, `e2 = C - A`, and `s = O - A`. The ray equation becomes
`s = u*e1 + v*e2 - t*D`. Taking dot products with cross products eliminates
two unknowns at a time:

```text
p   = cross(D, e2)
det = dot(e1, p)
u   = dot(s, p) / det
q   = cross(s, e1)
v   = dot(D, q) / det
t   = dot(e2, q) / det
```

A zero determinant means there is no unique intersection: parallel, coplanar,
and zero-direction rays return a miss. Both determinant signs are accepted,
allowing hits from either side. A hit requires `u >= 0`, `v >= 0`,
`u + v <= 1`, and `t_min <= t < t_max`. Directions need not be normalized.
No fixed determinant epsilon is used, since it would depend on triangle and
ray-direction scale. Very shallow angles can still amplify rounding error.

The unit normal is `normalize(cross(e1, e2))`, so vertex winding defines the
front side. It is passed to `set_face_normal`, which orients the recorded normal
against the incoming ray. Zero-area triangles (collinear or repeated vertices)
throw `std::invalid_argument` at construction. Edges and vertices are included;
this basic floating-point implementation does not guarantee watertight shared
edges for arbitrary geometry. Scene traversal keeps the first hit at an exact
distance tie, checking objects in insertion order.

## Indexed triangle meshes

`TriangleMesh` owns a vertex array and faces that refer to three vertex indices.
All faces in one mesh use the same scene material. Construction checks indices,
finite coordinates, and nonzero face area, then caches each flat face normal.
The initial implementation tests faces one by one; acceleration structures
remain a later step.

### Loading OBJ files

`load_obj` reads vertex positions and polygon faces into a `TriangleMesh`:

```cpp
#include "geometry/ObjLoader.h"

const pathtracer::TriangleMesh mesh =
    pathtracer::load_obj("assets/model.obj", material_id);
scene.add_hittable(mesh);
```

The loader supports positive and negative vertex indices, the common `v`,
`v/vt`, `v//vn`, and `v/vt/vn` face forms, and fan triangulation for planar
convex polygons. Texture coordinates, normals, groups, and material assignments
are ignored because `TriangleMesh` stores positions and one material for the
whole mesh. Concave and non-planar polygons are rejected so fan triangulation
cannot silently change their shape. Malformed geometry raises
`std::invalid_argument`; file open/read failures raise `std::runtime_error`.
OBJ paths are resolved relative to the JSON scene file.

```cpp
scene.add_hittable(pathtracer::TriangleMesh{
    {pathtracer::Point3{-1.0, 0.0, -2.0},
     pathtracer::Point3{1.0, 0.0, -2.0},
     pathtracer::Point3{0.0, 1.0, -2.0}},
    {{0, 1, 2}}, material_id});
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
./bench profile            # where the time goes (Instruments/sample/perf)
./bench list               # saved results and their labels
```

`./bench run` uses all cores. Pass `--threads 1` for single-threaded
experiments; `./bench profile` is single-threaded unless given `--threads N`.

`./bench scale [CASE ...]` measures speedup against thread count (default
1 2 4 6 8 9 10). It prints one table per case with speedup, efficiency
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
