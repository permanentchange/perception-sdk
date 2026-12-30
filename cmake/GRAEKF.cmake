include(${CMAKE_CURRENT_LIST_DIR}/GRAEModel.cmake)
add_library(grae_kf_backend OBJECT src/algorithms/grae_kf/config.cpp
    src/algorithms/grae_kf/pipeline.cpp src/algorithms/grae_kf/tracker.cpp)
perception_cpp(grae_kf_backend)
target_link_libraries(grae_kf_backend PRIVATE Eigen3::Eigen ${yaml_target} CUDA::cudart)
target_sources(perception PRIVATE $<TARGET_OBJECTS:grae_kf_backend> $<TARGET_OBJECTS:grae_kf_cpu>)
target_compile_definitions(perception PRIVATE PERCEPTION_HAS_GRAE_KF=1)
message(STATUS "GRAEKF: public GRAE + planar Kalman tracker enabled")
