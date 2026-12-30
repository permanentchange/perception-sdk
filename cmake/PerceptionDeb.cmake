# Only native builds of the real backend can be packaged as perception-sdk.
if(PERCEPTION_BUILD_MOCK OR
   (NOT PERCEPTION_ENABLE_CENTERPOINT_VOXEL AND NOT PERCEPTION_ENABLE_BEVFUSION_DET AND
    NOT PERCEPTION_ENABLE_GRAE_3DMOT AND NOT PERCEPTION_ENABLE_GRAE_KF AND NOT PERCEPTION_ENABLE_CV_PREDICTOR))
    message(FATAL_ERROR "DEB packaging requires at least one real backend")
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
# Only backends with the sparse encoder need this vendor binary and its
# Protobuf dependency. Keep the selected binary unchanged.
find_program(PERCEPTION_READELF readelf REQUIRED)
set(PERCEPTION_DEB_WITH_SPCONV OFF)
if(PERCEPTION_ENABLE_CENTERPOINT_VOXEL OR PERCEPTION_ENABLE_BEVFUSION_DET)
    set(PERCEPTION_DEB_WITH_SPCONV ON)
    # DebSpconvLink.cmake already checked ELF and configured the imported target.
    get_filename_component(spconv_binary "${SPCONV_LIBRARY}" REALPATH)
    install(FILES "${spconv_binary}" DESTINATION "${CMAKE_INSTALL_LIBDIR}/perception-sdk" RENAME libspconv.so)
    set_property(TARGET perception PROPERTY INSTALL_RPATH "$ORIGIN/perception-sdk;$ORIGIN")
else()
    set_property(TARGET perception PROPERTY INSTALL_RPATH "$ORIGIN")
endif()
set(PERCEPTION_DEB_WITH_GPU OFF)
if(PERCEPTION_ENABLE_CENTERPOINT_VOXEL OR PERCEPTION_ENABLE_BEVFUSION_DET OR PERCEPTION_ENABLE_GRAE_3DMOT OR PERCEPTION_ENABLE_GRAE_KF)
    set(PERCEPTION_DEB_WITH_GPU ON)
endif()
# Validate the installed ELF during every CPack staging run. An incompatible
# linker result is a packaging failure, not a broken but publishable DEB.
install(CODE "
    set(PERCEPTION_READELF \"${PERCEPTION_READELF}\")
    set(PERCEPTION_DEB_WITH_SPCONV \"${PERCEPTION_DEB_WITH_SPCONV}\")
    set(PERCEPTION_DEB_WITH_GPU \"${PERCEPTION_DEB_WITH_GPU}\")
    set(PERCEPTION_ELF \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:perception>\")
    include(\"${PROJECT_SOURCE_DIR}/cmake/VerifyDebElf.cmake\")
")
set(CPACK_GENERATOR DEB)
set(CPACK_PACKAGE_NAME perception-sdk)
set(CPACK_PACKAGE_VENDOR "Perception SDK")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Native C++ perception SDK (selected algorithms)")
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
set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= 2.34), libstdc++6, libgcc-s1, libyaml-cpp0.7")
if(PERCEPTION_DEB_WITH_SPCONV)
    string(APPEND CPACK_DEBIAN_PACKAGE_DEPENDS ", libprotobuf23")
endif()
include(CPack)
