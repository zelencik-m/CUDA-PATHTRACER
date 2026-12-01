cmake_minimum_required(VERSION 3.20)

project(cuda_pathtracer VERSION 0.1.0 LANGUAGES CXX)

find_package(Boost 1.75 CONFIG REQUIRED COMPONENTS json)
# std::async needs -pthread on Linux; on macOS threads are part of libc.
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(pathtracer_core
    src/accel/Bvh.cpp
    src/geometry/Aabb.cpp
    src/geometry/Ray.cpp
    src/geometry/ObjLoader.cpp
    src/geometry/Sphere.cpp
    src/geometry/Triangle.cpp
    src/geometry/TriangleIntersection.cpp
    src/geometry/TriangleMesh.cpp
    src/image/Image.cpp
    src/math/Vec3.cpp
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
target_compile_definitions(pathtracer_core PRIVATE
    PATHTRACER_DEFAULT_SCENE="${CMAKE_CURRENT_SOURCE_DIR}/scenes/default.json"
    # Recorded in --stats-json output so benchmark results describe their build.
    PATHTRACER_BUILD_TYPE="$<CONFIG>"
    PATHTRACER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
)

target_compile_options(pathtracer_core
    PRIVATE
        $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall;-Wextra;-Wpedantic>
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
    add_executable(triangle_mesh_tests tests/TriangleMeshTests.cpp)
    target_link_libraries(triangle_mesh_tests PRIVATE pathtracer_core)
    add_test(NAME triangle_mesh_tests COMMAND triangle_mesh_tests)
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
endif()
