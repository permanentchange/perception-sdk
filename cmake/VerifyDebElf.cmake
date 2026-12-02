# Executed on the staged, installed SDK, not the build-tree binary.
execute_process(COMMAND "${CMAKE_COMMAND}" -E env LC_ALL=C "${PERCEPTION_READELF}" -d "${PERCEPTION_ELF}"
    RESULT_VARIABLE elf_status OUTPUT_VARIABLE elf_dynamic ERROR_VARIABLE elf_error)
if(NOT elf_status EQUAL 0)
    message(FATAL_ERROR "Cannot inspect packaged SDK ELF: ${PERCEPTION_ELF}: ${elf_error}")
endif()
if(NOT elf_dynamic MATCHES "\\(NEEDED\\)[^\n]*\\[libspconv\\.so\\]")
    message(FATAL_ERROR "Packaged SDK must have DT_NEEDED libspconv.so: ${elf_dynamic}")
endif()
if(elf_dynamic MATCHES "\\(NEEDED\\)[^\n]*\\[[^]\n]*/[^]\n]*\\]")
    message(FATAL_ERROR "Packaged SDK contains path-valued DT_NEEDED: ${elf_dynamic}")
endif()
# Exact relative install RUNPATH (or RPATH on toolchains using old dtags).
if(NOT elf_dynamic MATCHES "\\((RUNPATH|RPATH)\\)[^\n]*\\[\\$ORIGIN/perception-sdk:\\$ORIGIN\\]")
    message(FATAL_ERROR "Packaged SDK has unexpected RPATH/RUNPATH: ${elf_dynamic}")
endif()
message(STATUS "Verified packaged SDK DT_NEEDED and relative runtime path: ${PERCEPTION_ELF}")
