cmake_minimum_required(VERSION 3.22)
project(MinimalCenterPoint LANGUAGES CXX)

# This example requires a real installed backend, never Mock or no-backend.
# [SDK API] Resolve the real installed CenterPoint public component.
find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS CenterPointVoxel)

# [EXAMPLE ONLY] BIN reader, adapter and printer live in main.cpp.
add_executable(minimal_centerpoint main.cpp)
target_compile_features(minimal_centerpoint PRIVATE cxx_std_17)
set_target_properties(minimal_centerpoint PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(minimal_centerpoint PRIVATE Perception::perception)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(minimal_centerpoint PRIVATE -Wall -Wextra -Wpedantic)
endif()
