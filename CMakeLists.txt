cmake_minimum_required(VERSION 3.20)

project(cuda_pathtracer VERSION 0.1.0 LANGUAGES CXX)

# The CUDA backend is optional, so the CPU renderer still builds on machines
# without an NVIDIA toolkit (such as macOS). The cuda-* presets turn it on.
option(PATHTRACER_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)
if(PATHTRACER_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "PATHTRACER_CUDA is ON but no CUDA compiler was found. Install the CUDA "
            "toolkit, or point CMAKE_CUDA_COMPILER (or the CUDACXX variable) at nvcc.")
    endif()
    # 86 = compute capability 8.6 (RTX 30xx, Ampere). Override with
    # -DCMAKE_CUDA_ARCHITECTURES=... for other GPUs.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
endif()

find_package(Boost 1.75 CONFIG REQUIRED COMPONENTS json)
# std::async needs -pthread on Linux; on macOS threads are part of libc.
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(pathtracer_core
    src/accel/Bvh.cpp
    src/geometry/Aabb.cpp
    src/geometry/ObjLoader.cpp
    src/geometry/Triangle.cpp
    src/image/Image.cpp
    src/rendering/Camera.cpp
    src/rendering/PathIntegrator.cpp
    src/rendering/RenderConfig.cpp
    src/rendering/RenderStats.cpp
    src/rendering/Renderer.cpp
    src/rendering/Sampler.cpp
    src/scene/Scene.cpp
    src/scene/SceneLoader.cpp
)

target_include_directories(pathtracer_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(pathtracer_core PUBLIC Boost::json Threads::Threads)
if(PATHTRACER_CUDA)
    # Lets code (and tests) know the CUDA backend can be compiled in.
    target_compile_definitions(pathtracer_core PUBLIC PATHTRACER_HAS_CUDA)
    target_sources(pathtracer_core PRIVATE
        src/cuda/CudaDebug.cu
        src/cuda/CudaRenderer.cu
        src/cuda/GpuScene.cu
        src/cuda/MegaKernel.cu
    )
    # -lineinfo maps GPU instructions to source lines for compute-sanitizer and
    # Nsight Compute; it does not change the generated code.
    # --warn-on-double-precision-use: device code must stay in float (FP64 runs
    # at 1/64 rate here), and a stray 0.5 literal is easy to miss.
    target_compile_options(pathtracer_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xptxas=--warn-on-double-precision-use>)
    # Register cap for the megakernel only (experiment 016). Empty = the
    # compiler's choice (56 at the time). A lower cap raises occupancy but may
    # spill registers to local memory; the stats JSON records the result
    # (gpu.kernel_registers, kernel_local_bytes, kernel_warps_per_sm).
    set(PATHTRACER_CUDA_MAXRREGCOUNT "" CACHE STRING
        "Max registers per thread for the megakernel (-maxrregcount); empty = no cap")
    if(PATHTRACER_CUDA_MAXRREGCOUNT)
        set_source_files_properties(src/cuda/MegaKernel.cu PROPERTIES
            COMPILE_OPTIONS "-maxrregcount=${PATHTRACER_CUDA_MAXRREGCOUNT}")
    endif()
endif()
target_compile_definitions(pathtracer_core PRIVATE
    PATHTRACER_DEFAULT_SCENE="${CMAKE_CURRENT_SOURCE_DIR}/scenes/default.json"
    # Recorded in --stats-json output so benchmark results describe their build.
    PATHTRACER_BUILD_TYPE="$<CONFIG>"
    PATHTRACER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
)

target_compile_options(pathtracer_core
    PRIVATE
        # C++ files only: nvcc does not accept these flags for .cu files.
        $<$<COMPILE_LANG_AND_ID:CXX,AppleClang,Clang,GNU>:-Wall;-Wextra;-Wpedantic>
)

add_executable(pathtracer src/main.cpp src/cli/Console.cpp src/cli/MemoryStats.cpp)
target_link_libraries(pathtracer PRIVATE pathtracer_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(vec3_tests tests/Vec3Tests.cpp)
    target_link_libraries(vec3_tests PRIVATE pathtracer_core)
    add_test(NAME vec3_tests COMMAND vec3_tests)
    add_executable(ray_tests tests/RayTests.cpp)
    target_link_libraries(ray_tests PRIVATE pathtracer_core)
    add_test(NAME ray_tests COMMAND ray_tests)
    add_executable(aabb_tests tests/AabbTests.cpp)
    target_link_libraries(aabb_tests PRIVATE pathtracer_core)
    add_test(NAME aabb_tests COMMAND aabb_tests)
    add_executable(bvh_tests tests/BvhTests.cpp)
    target_link_libraries(bvh_tests PRIVATE pathtracer_core)
    add_test(NAME bvh_tests COMMAND bvh_tests)
    add_executable(sphere_tests tests/SphereTests.cpp)
    target_link_libraries(sphere_tests PRIVATE pathtracer_core)
    add_test(NAME sphere_tests COMMAND sphere_tests)
    add_executable(triangle_tests tests/TriangleTests.cpp)
    target_link_libraries(triangle_tests PRIVATE pathtracer_core)
    add_test(NAME triangle_tests COMMAND triangle_tests)
    add_executable(mesh_tests tests/MeshTests.cpp)
    target_link_libraries(mesh_tests PRIVATE pathtracer_core)
    add_test(NAME mesh_tests COMMAND mesh_tests)
    add_executable(obj_loader_tests tests/ObjLoaderTests.cpp)
    target_link_libraries(obj_loader_tests PRIVATE pathtracer_core)
    add_test(NAME obj_loader_tests COMMAND obj_loader_tests)
    add_executable(scene_tests tests/SceneTests.cpp)
    target_link_libraries(scene_tests PRIVATE pathtracer_core)
    add_test(NAME scene_tests COMMAND scene_tests)
    add_executable(scene_loader_tests tests/SceneLoaderTests.cpp)
    target_link_libraries(scene_loader_tests PRIVATE pathtracer_core)
    add_test(NAME scene_loader_tests COMMAND scene_loader_tests)
    add_executable(camera_tests tests/CameraTests.cpp)
    target_link_libraries(camera_tests PRIVATE pathtracer_core)
    add_test(NAME camera_tests COMMAND camera_tests)
    add_executable(path_integrator_tests tests/PathIntegratorTests.cpp)
    target_link_libraries(path_integrator_tests PRIVATE pathtracer_core)
    add_test(NAME path_integrator_tests COMMAND path_integrator_tests)
    add_executable(sampler_tests tests/SamplerTests.cpp)
    target_link_libraries(sampler_tests PRIVATE pathtracer_core)
    add_test(NAME sampler_tests COMMAND sampler_tests)
    add_executable(renderer_tests tests/RendererTests.cpp)
    target_link_libraries(renderer_tests PRIVATE pathtracer_core)
    add_test(NAME renderer_tests COMMAND renderer_tests)
    add_executable(image_tests tests/ImageTests.cpp)
    target_link_libraries(image_tests PRIVATE pathtracer_core)
    add_test(NAME image_tests COMMAND image_tests)
    if(PATHTRACER_CUDA)
        # GPU tests: need a CUDA device to run.
        add_executable(cuda_rng_tests tests/CudaRngTests.cpp)
        target_link_libraries(cuda_rng_tests PRIVATE pathtracer_core)
        add_test(NAME cuda_rng_tests COMMAND cuda_rng_tests)
        add_executable(cuda_scene_tests tests/CudaSceneTests.cu)
        target_link_libraries(cuda_scene_tests PRIVATE pathtracer_core)
        target_compile_definitions(cuda_scene_tests PRIVATE
            PATHTRACER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        add_test(NAME cuda_scene_tests COMMAND cuda_scene_tests)
        add_executable(cuda_render_tests tests/CudaRenderTests.cpp)
        target_link_libraries(cuda_render_tests PRIVATE pathtracer_core)
        target_compile_definitions(cuda_render_tests PRIVATE
            PATHTRACER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        add_test(NAME cuda_render_tests COMMAND cuda_render_tests)
    endif()
endif()
