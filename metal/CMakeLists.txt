cmake_minimum_required(VERSION 3.24)
project(aether_metal_rt LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

# Collect all MSL 4.1 kernel sources
file(GLOB METAL_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.metal")
# Exclude header-only common.metal from direct compilation
list(FILTER METAL_SOURCES EXCLUDE REGEX ".*/common\\.metal$")

set(AIR_FILES "")
foreach(MFILE ${METAL_SOURCES})
    get_filename_component(MNAME ${MFILE} NAME_WE)
    set(AIR_OUT "${CMAKE_CURRENT_BINARY_DIR}/${MNAME}.air")
    add_custom_command(
        OUTPUT "${AIR_OUT}"
        COMMAND xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math
                -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                -c "${MFILE}" -o "${AIR_OUT}"
        DEPENDS "${MFILE}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common.metal"
        COMMENT "Compiling MSL 4.1 kernel: ${MNAME}.metal"
        VERBATIM
    )
    list(APPEND AIR_FILES "${AIR_OUT}")
endforeach()

set(METALLIB_OUT "${CMAKE_CURRENT_BINARY_DIR}/aether_kernels.metallib")
add_custom_command(
    OUTPUT "${METALLIB_OUT}"
    COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o "${METALLIB_OUT}"
    DEPENDS ${AIR_FILES}
    COMMENT "Linking aether_kernels.metallib"
    VERBATIM
)

add_custom_target(aether_metallib ALL DEPENDS "${METALLIB_OUT}")

add_library(aether_metal_rt STATIC
    runtime/aether_metal_rt.mm
)
target_include_directories(aether_metal_rt PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/runtime")
target_compile_options(aether_metal_rt PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
add_dependencies(aether_metal_rt aether_metallib)
