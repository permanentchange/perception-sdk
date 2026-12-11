cmake_minimum_required(VERSION 3.22)
project(StreamingBEVFusionDet LANGUAGES CXX)

# Independent external consumer of an installed real BEVFusionDet component.
# [SDK API] Require an installed real BEVFusionDet public component.
find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS BEVFusionDet)
# [EXAMPLE ONLY] YAML/JPEG/PNG are needed by our prepared-frame file reader,
# not by the public BEVFusionDet C++ API.
find_package(yaml-cpp CONFIG REQUIRED)
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)

add_executable(streaming_bevfusion_det
    main.cpp
    ../bevfusion_det_support/prepared_frame.cpp) # [EXAMPLE ONLY]
target_compile_features(streaming_bevfusion_det PRIVATE cxx_std_17)
set_target_properties(streaming_bevfusion_det PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(streaming_bevfusion_det PRIVATE ../bevfusion_det_support)
if(TARGET yaml-cpp::yaml-cpp)
    target_link_libraries(streaming_bevfusion_det PRIVATE yaml-cpp::yaml-cpp)
else()
    target_link_libraries(streaming_bevfusion_det PRIVATE yaml-cpp)
endif()
target_link_libraries(streaming_bevfusion_det PRIVATE Perception::perception JPEG::JPEG PNG::PNG)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(streaming_bevfusion_det PRIVATE -Wall -Wextra -Wpedantic)
endif()
