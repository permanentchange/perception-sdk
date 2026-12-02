# Only native builds of the real backend can be packaged as perception-sdk.
if(PERCEPTION_BUILD_MOCK OR NOT PERCEPTION_ENABLE_CENTERPOINT_VOXEL)
    message(FATAL_ERROR "DEB packaging requires the real CenterPoint-Voxel backend")
endif()
if(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "DEB packaging requires a native target build")
endif()
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(deb_arch amd64)
elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(deb_arch arm64)
else()
    message(FATAL_ERROR "Unsupported DEB target: ${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(NOT CMAKE_INSTALL_PREFIX STREQUAL "/usr" OR
   NOT CMAKE_INSTALL_LIBDIR STREQUAL "lib/${CMAKE_SYSTEM_PROCESSOR}-linux-gnu" OR
   NOT CMAKE_INSTALL_INCLUDEDIR STREQUAL "include" OR
   NOT CMAKE_INSTALL_BINDIR STREQUAL "bin" OR
   NOT CMAKE_INSTALL_DATADIR STREQUAL "share")
    message(FATAL_ERROR "DEB packaging requires /usr and standard multiarch install directories; use the platform installer --package")
endif()
if(NOT PERCEPTION_DEB_REVISION MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "PERCEPTION_DEB_REVISION must be a positive integer")
endif()
# Bundle only the selected binary in a private subdirectory. Preserve its actual
# contents, not a symlink into the source tree. Reject absolute DT_NEEDED risks.
find_program(PERCEPTION_READELF readelf REQUIRED)
execute_process(COMMAND "${PERCEPTION_READELF}" -d "${SPCONV_LIBRARY}"
    RESULT_VARIABLE elf_status OUTPUT_VARIABLE elf_dynamic ERROR_VARIABLE elf_error)
if(NOT elf_status EQUAL 0 OR NOT elf_dynamic MATCHES "SONAME[^\n]*\\[libspconv\\.so\\]")
    message(FATAL_ERROR "DEB requires a libspconv binary with SONAME libspconv.so: ${elf_error}")
endif()
get_filename_component(spconv_binary "${SPCONV_LIBRARY}" REALPATH)
install(FILES "${spconv_binary}" DESTINATION "${CMAKE_INSTALL_LIBDIR}/perception-sdk" RENAME libspconv.so)
set_property(TARGET perception PROPERTY INSTALL_RPATH "$ORIGIN/perception-sdk;$ORIGIN")
set(CPACK_GENERATOR DEB)
set(CPACK_PACKAGE_NAME perception-sdk)
set(CPACK_PACKAGE_VENDOR "Perception SDK")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Native C++ perception SDK (CenterPoint-Voxel)")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "${PERCEPTION_DEB_MAINTAINER}")
set(CPACK_DEBIAN_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_DEBIAN_PACKAGE_RELEASE "${PERCEPTION_DEB_REVISION}")
set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "${deb_arch}")
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION libs)
# CUDA/TensorRT may be installed from tar archives, not dpkg packages. Do not
# invent apt package dependencies or bundle the system GPU stack.
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)
set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= 2.34), libstdc++6, libgcc-s1, libyaml-cpp0.7, libprotobuf23")
include(CPack)
