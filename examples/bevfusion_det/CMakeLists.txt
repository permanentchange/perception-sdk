cmake_minimum_required(VERSION 3.22)
project(BEVFusionDetConsumer LANGUAGES CXX)
# [SDK API] The installed public SDK component.
find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS BEVFusionDet)
# [EXAMPLE ONLY] YAML/JPEG/PNG serve the offline CLI test inputs, not
# production C++ applications supplying a FrameBundle directly.
find_package(yaml-cpp CONFIG REQUIRED)
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
add_executable(bevfusion_det_consumer main.cpp ../bevfusion_det_support/prepared_frame.cpp)
target_compile_features(bevfusion_det_consumer PRIVATE cxx_std_17)
if(TARGET yaml-cpp::yaml-cpp)
    set(yaml_target yaml-cpp::yaml-cpp)
else()
    set(yaml_target yaml-cpp)
endif()
target_link_libraries(bevfusion_det_consumer PRIVATE Perception::perception ${yaml_target} JPEG::JPEG PNG::PNG)
