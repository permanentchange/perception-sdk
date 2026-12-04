cmake_minimum_required(VERSION 3.22)
project(GRAE3DMOTConsumer LANGUAGES CXX)
# [SDK API] Require the real, installed tracker component.
find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS GRAE3DMOT)
add_executable(grae_3dmot_consumer main.cpp)
target_compile_features(grae_3dmot_consumer PRIVATE cxx_std_17)
target_link_libraries(grae_3dmot_consumer PRIVATE Perception::perception)
