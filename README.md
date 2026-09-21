# CUDA Path Tracer

An incremental C++ path tracer built as a performance-engineering and CUDA
learning project.

## Build

```sh
cmake -S . -B build
cmake --build build
```

## Run

The current executable writes a simple gradient image. This verifies the math,
configuration, image storage, and PPM output building blocks before ray tracing
is added.

```sh
./build/pathtracer --width 800 --height 450 --output image.ppm
```

Run `./build/pathtracer --help` to see all options.

## Test

```sh
ctest --test-dir build --output-on-failure
```
