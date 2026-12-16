include(${CMAKE_CURRENT_LIST_DIR}/GpuDependencies.cmake)
add_library(centerpoint_backend OBJECT
    src/algorithms/centerpoint_voxel/config.cpp src/algorithms/centerpoint_voxel/runtime.cpp
    src/algorithms/centerpoint_voxel/voxelize.cu src/algorithms/centerpoint_voxel/decode.cu)
perception_cpp(centerpoint_backend)
# Third-party headers may emit warnings internally (notably TensorRT 8.6).
# Keep -Werror for our own C++ sources, not vendor header internals.
target_include_directories(centerpoint_backend SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${SPCONV_ROOT}/include ${parser_dir})
target_link_libraries(centerpoint_backend PRIVATE ${yaml_target} CUDA::cudart)
set_target_properties(centerpoint_backend PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_VISIBILITY_PRESET hidden)
set(spconv_link "${SPCONV_LIBRARY}")
if(PERCEPTION_ENABLE_DEB)
    include(cmake/DebSpconvLink.cmake)
    set(spconv_link perception_deb_spconv)
endif()
set(centerpoint_libraries ${yaml_target} CUDA::cudart ${TENSORRT_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY}
    perception_spconv_parser ${spconv_link} protobuf::libprotobuf)
target_sources(perception PRIVATE $<TARGET_OBJECTS:centerpoint_core> $<TARGET_OBJECTS:centerpoint_backend>
    src/algorithms/centerpoint_voxel/detector.cpp)
target_compile_definitions(perception PRIVATE PERCEPTION_HAS_CENTERPOINT_VOXEL=1)
target_link_libraries(perception PRIVATE ${centerpoint_libraries})
if(BUILD_TESTING OR PERCEPTION_BUILD_EXAMPLES)
    add_executable(centerpoint_reference tools/centerpoint_voxel/centerpoint_reference.cpp $<TARGET_OBJECTS:perception_profiling> $<TARGET_OBJECTS:centerpoint_core> $<TARGET_OBJECTS:centerpoint_backend>)
    perception_cpp(centerpoint_reference)
    target_link_libraries(centerpoint_reference PRIVATE ${centerpoint_libraries})
endif()
get_filename_component(spconv_dir ${SPCONV_LIBRARY} DIRECTORY)
set_property(TARGET perception APPEND PROPERTY BUILD_RPATH ${spconv_dir})
message(STATUS "CenterPoint: CUDA ${CUDAToolkit_VERSION}, architecture ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CenterPoint: TensorRT ${TENSORRT_LIBRARY}, libspconv ${SPCONV_LIBRARY}")
