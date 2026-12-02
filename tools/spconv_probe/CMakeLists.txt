cmake_minimum_required(VERSION 3.22)
project(PerceptionSpconvProbe LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
find_package(Protobuf REQUIRED)
set(SPCONV_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../third_party/libspconv" CACHE PATH "SDK libspconv distribution")
set(SPCONV_LIBRARY "" CACHE FILEPATH "Explicit selected libspconv.so")
if(NOT EXISTS "${SPCONV_LIBRARY}")
    message(FATAL_ERROR "Set SPCONV_LIBRARY to the SDK target binary")
endif()
set(parser_dir "${SPCONV_ROOT}/parser")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${generated}")
add_custom_command(OUTPUT "${generated}/onnx/onnx-ml.pb.cc" "${generated}/onnx/onnx-operators-ml.pb.cc"
    COMMAND ${Protobuf_PROTOC_EXECUTABLE} --proto_path=${parser_dir} --cpp_out=${generated}
        ${parser_dir}/onnx/onnx-ml.proto ${parser_dir}/onnx/onnx-operators-ml.proto
    DEPENDS ${parser_dir}/onnx/onnx-ml.proto ${parser_dir}/onnx/onnx-operators-ml.proto VERBATIM)
add_executable(spconv_model_probe main.cpp "${parser_dir}/onnx-parser.cpp"
    "${generated}/onnx/onnx-ml.pb.cc" "${generated}/onnx/onnx-operators-ml.pb.cc")
target_compile_features(spconv_model_probe PRIVATE cxx_std_17)
target_include_directories(spconv_model_probe PRIVATE "${SPCONV_ROOT}/include" "${parser_dir}" "${generated}")
target_link_libraries(spconv_model_probe PRIVATE "${SPCONV_LIBRARY}" CUDA::cudart protobuf::libprotobuf)
get_filename_component(spconv_libdir "${SPCONV_LIBRARY}" DIRECTORY)
set_target_properties(spconv_model_probe PROPERTIES BUILD_RPATH "${spconv_libdir};${CUDAToolkit_LIBRARY_DIR}")
