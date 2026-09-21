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
./run.sh --width 800 --height 450 --output image.ppm
```

Run `./run.sh --help` to see all options. The current renderer draws a
normal-colored sphere over a direction gradient.

To build without running:

```sh
cmake -S . -B build
cmake --build build
```

## Test

```sh
ctest --test-dir build --output-on-failure
```
