# CUDA Path Tracer

An incremental C++ path tracer built as a performance-engineering and CUDA
learning project.

## Build

```sh
cmake -S . -B build
cmake --build build
```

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

Run `./run.sh --help` to see all options. The renderer follows diffuse paths
through the scene using cosine-weighted Lambertian scattering. Samples are
accumulated in linear color, then gamma-corrected when the PPM is written.

Camera settings are currently configured in C++. Copy `arguments.config` in
`main.cpp` before calling `render`, then set the viewpoint:

```cpp
auto config = arguments.config;
config.camera_position = pathtracer::Point3{2.0, 1.0, 2.0};
config.camera_target = pathtracer::Point3{0.0, 0.0, -1.0};
config.camera_up = pathtracer::Vec3{0.0, 1.0, 0.0};
config.vertical_fov_degrees = 60.0;
pathtracer::Image image = pathtracer::render(scene, config);
```

The target determines the viewing direction; the up vector determines camera
roll and need not be perpendicular to that direction. Position and target must
be distinct, and up must be nonzero and not parallel to the viewing direction.

To build without running:

```sh
cmake -S . -B build
cmake --build build
```

## Triangles

Add a flat-shaded triangle using three vertices and an existing scene material:

```cpp
scene.add_triangle(pathtracer::Triangle{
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
distance tie, checking spheres before triangles.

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
scene.add_triangle_mesh(mesh);
```

The loader supports positive and negative vertex indices, the common `v`,
`v/vt`, `v//vn`, and `v/vt/vn` face forms, and fan triangulation for planar
convex polygons. Texture coordinates, normals, groups, and material assignments
are ignored because `TriangleMesh` stores positions and one material for the
whole mesh. Concave and non-planar polygons are rejected so fan triangulation
cannot silently change their shape. Malformed geometry raises
`std::invalid_argument`; file open/read failures raise `std::runtime_error`.
The default scene loads its violet foreground cube from `assets/cube.obj`; CMake
embeds the source asset directory in the renderer so the example runs from any
working directory.

```cpp
scene.add_triangle_mesh(pathtracer::TriangleMesh{
    {pathtracer::Point3{-1.0, 0.0, -2.0},
     pathtracer::Point3{1.0, 0.0, -2.0},
     pathtracer::Point3{0.0, 1.0, -2.0}},
    {{0, 1, 2}}, material_id});
```

## Test

```sh
ctest --test-dir build --output-on-failure
```
