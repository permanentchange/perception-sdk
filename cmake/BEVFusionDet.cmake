include(${CMAKE_CURRENT_LIST_DIR}/GpuDependencies.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/CudaOps.cmake)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" bf_trt_major_line REGEX "^#define[ \t]+NV_TENSORRT_MAJOR[ \t]+[0-9]+")
file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" bf_trt_minor_line REGEX "^#define[ \t]+NV_TENSORRT_MINOR[ \t]+[0-9]+")
string(REGEX MATCH "[0-9]+" bf_trt_major "${bf_trt_major_line}")
string(REGEX MATCH "[0-9]+" bf_trt_minor "${bf_trt_minor_line}")
if(NOT bf_trt_major STREQUAL "10" OR bf_trt_minor STREQUAL "" OR bf_trt_minor LESS 3)
    message(FATAL_ERROR "BEVFusionDet requires TensorRT 10.3 or later within major 10")
endif()
add_library(bevfusion_det_ops OBJECT src/algorithms/bevfusion_det/ops.cpp
    src/algorithms/bevfusion_det/static_plan.cpp)
perception_cpp(bevfusion_det_ops)
target_link_libraries(bevfusion_det_ops PRIVATE Eigen3::Eigen)
target_compile_options(bevfusion_det_ops PRIVATE -ffp-contract=off)
add_library(bevfusion_det_image_preprocess OBJECT
    src/algorithms/bevfusion_det/image_preprocess.cpp
    src/algorithms/bevfusion_det/image_preprocess.cu)
perception_cpp(bevfusion_det_image_preprocess)
target_link_libraries(bevfusion_det_image_preprocess PRIVATE Eigen3::Eigen CUDA::cudart)
target_compile_options(bevfusion_det_image_preprocess PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true>")
set_target_properties(bevfusion_det_image_preprocess PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_VISIBILITY_PRESET hidden)
add_library(bevfusion_det_voxelization OBJECT
    src/algorithms/bevfusion_det/voxelize.cpp src/algorithms/bevfusion_det/voxelize.cu
    src/algorithms/bevfusion_det/sparse_depth.cpp src/algorithms/bevfusion_det/sparse_depth.cu)
perception_cpp(bevfusion_det_voxelization)
target_link_libraries(bevfusion_det_voxelization PRIVATE Eigen3::Eigen CUDA::cudart)
target_compile_options(bevfusion_det_voxelization PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--ftz=false>")
set_target_properties(bevfusion_det_voxelization PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_VISIBILITY_PRESET hidden)
add_library(bevfusion_det_backend OBJECT src/algorithms/bevfusion_det/model.cpp
    src/algorithms/bevfusion_det/runtime.cpp src/algorithms/bevfusion_det/engine.cpp
    src/algorithms/bevfusion_det/kernels.cu)
perception_cpp(bevfusion_det_backend)
target_include_directories(bevfusion_det_backend SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${SPCONV_ROOT}/include ${parser_dir})
target_link_libraries(bevfusion_det_backend PRIVATE ${yaml_target} Eigen3::Eigen CUDA::cudart)
target_compile_options(bevfusion_det_backend PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
set_target_properties(bevfusion_det_backend PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_VISIBILITY_PRESET hidden)
target_sources(perception PRIVATE $<TARGET_OBJECTS:bevfusion_det_ops> $<TARGET_OBJECTS:bevfusion_det_backend>
    $<TARGET_OBJECTS:bevfusion_det_image_preprocess> $<TARGET_OBJECTS:bevfusion_det_voxelization>
    $<TARGET_OBJECTS:perception_cuda_ops>)
# Use the common DEB-safe libspconv target for either or both GPU backends.
# The vendor binary can lack a SONAME; raw-path linking can break installed ELF.
if(PERCEPTION_ENABLE_DEB)
    # Also support a BEVFusionDet-only DEB: CenterPoint may not have run.
    include(${CMAKE_CURRENT_LIST_DIR}/DebSpconvLink.cmake)
endif()
set(bf_spconv_link "${SPCONV_LIBRARY}")
if(TARGET perception_deb_spconv)
    set(bf_spconv_link perception_deb_spconv)
endif()
target_link_libraries(perception PRIVATE ${yaml_target} CUDA::cudart ${TENSORRT_LIBRARY}
    ${TENSORRT_PLUGIN_LIBRARY} perception_spconv_parser ${bf_spconv_link} protobuf::libprotobuf)
get_filename_component(bf_spconv_dir ${SPCONV_LIBRARY} DIRECTORY)
set_property(TARGET perception APPEND PROPERTY BUILD_RPATH ${bf_spconv_dir})
if(PERCEPTION_BUILD_EXAMPLES)
    find_package(JPEG REQUIRED)
    add_executable(bevfusion_det_demo examples/bevfusion_det/main.cpp
        examples/bevfusion_det_support/prepared_frame.cpp)
    perception_cpp(bevfusion_det_demo)
    target_compile_definitions(bevfusion_det_demo PRIVATE PERCEPTION_DEMO_CUDA=1)
    target_link_libraries(bevfusion_det_demo PRIVATE perception ${yaml_target} JPEG::JPEG CUDA::cudart)
endif()
if(BUILD_TESTING)
    add_executable(bevfusion_det_contract_test tests/bevfusion_det_contract.cpp $<TARGET_OBJECTS:bevfusion_det_ops>)
    perception_cpp(bevfusion_det_contract_test)
    target_link_libraries(bevfusion_det_contract_test PRIVATE Eigen3::Eigen)
    add_test(NAME bevfusion_det_contract COMMAND bevfusion_det_contract_test)
    add_executable(perception_cuda_ops_test tests/cuda_ops.cu $<TARGET_OBJECTS:perception_cuda_ops>)
    perception_cpp(perception_cuda_ops_test)
    target_link_libraries(perception_cuda_ops_test PRIVATE CUDA::cudart)
    set_target_properties(perception_cuda_ops_test PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_VISIBILITY_PRESET hidden)
    add_test(NAME cuda_ops COMMAND perception_cuda_ops_test)
    set_tests_properties(cuda_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    add_executable(bevfusion_det_module_probe tools/bevfusion_det_module_probe.cpp
        src/algorithms/bevfusion_det/module_probe.cpp $<TARGET_OBJECTS:perception_profiling> $<TARGET_OBJECTS:bevfusion_det_ops> $<TARGET_OBJECTS:bevfusion_det_backend> $<TARGET_OBJECTS:bevfusion_det_image_preprocess> $<TARGET_OBJECTS:bevfusion_det_voxelization>
        $<TARGET_OBJECTS:perception_cuda_ops>)
    perception_cpp(bevfusion_det_module_probe)
    # The diagnostic-only source directly includes Eigen and vendor parser/engine headers.
    target_include_directories(bevfusion_det_module_probe SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${SPCONV_ROOT}/include ${parser_dir})
    target_link_libraries(bevfusion_det_module_probe PRIVATE ${yaml_target} Eigen3::Eigen CUDA::cudart ${TENSORRT_LIBRARY}
        ${TENSORRT_PLUGIN_LIBRARY} perception_spconv_parser ${SPCONV_LIBRARY} protobuf::libprotobuf)
    add_executable(bevfusion_det_ops_test tests/bevfusion_det_ops.cpp $<TARGET_OBJECTS:bevfusion_det_ops>)
    perception_cpp(bevfusion_det_ops_test)
    target_link_libraries(bevfusion_det_ops_test PRIVATE Eigen3::Eigen)
    add_test(NAME bevfusion_det_ops COMMAND bevfusion_det_ops_test)
    add_executable(bevfusion_det_reference_test tests/bevfusion_det_reference.cpp $<TARGET_OBJECTS:bevfusion_det_ops>)
    perception_cpp(bevfusion_det_reference_test)
    target_link_libraries(bevfusion_det_reference_test PRIVATE Eigen3::Eigen)
    target_compile_options(bevfusion_det_reference_test PRIVATE -ffp-contract=off)
    add_test(NAME bevfusion_det_reference COMMAND bevfusion_det_reference_test)
    add_executable(bevfusion_det_image_preprocess_test tests/bevfusion_det_image_preprocess.cpp
        $<TARGET_OBJECTS:bevfusion_det_ops> $<TARGET_OBJECTS:bevfusion_det_image_preprocess>
        $<TARGET_OBJECTS:perception_profiling>)
    perception_cpp(bevfusion_det_image_preprocess_test)
    target_link_libraries(bevfusion_det_image_preprocess_test PRIVATE Eigen3::Eigen CUDA::cudart)
    target_compile_options(bevfusion_det_image_preprocess_test PRIVATE -ffp-contract=off)
    add_test(NAME bevfusion_det_image_preprocess COMMAND bevfusion_det_image_preprocess_test)
    set_tests_properties(bevfusion_det_image_preprocess PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    add_executable(bevfusion_det_voxelization_test tests/bevfusion_det_voxelization.cpp
        $<TARGET_OBJECTS:bevfusion_det_ops> $<TARGET_OBJECTS:bevfusion_det_voxelization>
        $<TARGET_OBJECTS:perception_cuda_ops> $<TARGET_OBJECTS:perception_profiling>)
    perception_cpp(bevfusion_det_voxelization_test)
    target_link_libraries(bevfusion_det_voxelization_test PRIVATE Eigen3::Eigen CUDA::cudart)
    target_compile_options(bevfusion_det_voxelization_test PRIVATE -ffp-contract=off)
    add_test(NAME bevfusion_det_voxelization COMMAND bevfusion_det_voxelization_test)
    set_tests_properties(bevfusion_det_voxelization PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    add_executable(bevfusion_det_sparse_depth_test tests/bevfusion_det_sparse_depth.cpp
        $<TARGET_OBJECTS:bevfusion_det_ops> $<TARGET_OBJECTS:bevfusion_det_voxelization>
        $<TARGET_OBJECTS:perception_cuda_ops> $<TARGET_OBJECTS:perception_profiling>)
    perception_cpp(bevfusion_det_sparse_depth_test)
    target_link_libraries(bevfusion_det_sparse_depth_test PRIVATE Eigen3::Eigen CUDA::cudart)
    target_compile_options(bevfusion_det_sparse_depth_test PRIVATE -ffp-contract=off)
    add_test(NAME bevfusion_det_sparse_depth COMMAND bevfusion_det_sparse_depth_test)
    set_tests_properties(bevfusion_det_sparse_depth PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    add_executable(bevfusion_det_branch_schedule_test tests/bevfusion_det_branch_schedule.cu
        $<TARGET_OBJECTS:perception_profiling>)
    perception_cpp(bevfusion_det_branch_schedule_test)
    target_link_libraries(bevfusion_det_branch_schedule_test PRIVATE CUDA::cudart)
    set_target_properties(bevfusion_det_branch_schedule_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME bevfusion_det_branch_schedule COMMAND bevfusion_det_branch_schedule_test)
    set_tests_properties(bevfusion_det_branch_schedule PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
