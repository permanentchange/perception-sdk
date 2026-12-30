include_guard(GLOBAL)
# CPU-safe private YAML dependency; no GPU discovery.
find_package(yaml-cpp CONFIG REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
    set(yaml_target yaml-cpp::yaml-cpp)
else()
    set(yaml_target yaml-cpp)
endif()
