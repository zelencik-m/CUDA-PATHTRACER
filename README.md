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

## Test

```sh
ctest --test-dir build --output-on-failure
```
