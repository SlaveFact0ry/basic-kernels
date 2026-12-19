# bk_common: the command line, the registry, the case files and the driver that the runners share.
#
# It holds no registration object. The linker takes an object file out of a static library only when something
# already linked refers to it, and nothing refers to a registration, so a registration placed here would be dropped
# without a word. The per-op host files are direct sources of each runner executable instead.

# cnpy (third_party/cnpy/README.md), built with these rules rather than its own CMakeLists.txt. cnpy.h includes
# zlib.h, and cnpy.cpp calls zlib for .npz files, which the runners do not read.
find_package(ZLIB)
if(NOT ZLIB_FOUND)
  message(FATAL_ERROR
    "The C++ runners need the zlib development files (zlib.h and the zlib library), which the vendored cnpy "
    "includes; on Ubuntu they are the package zlib1g-dev. Install them, or ask whoever administers this machine.")
endif()
message(STATUS "zlib for cnpy: ${ZLIB_INCLUDE_DIRS}/zlib.h, version ${ZLIB_VERSION_STRING}")

add_library(bk_cnpy STATIC "${PROJECT_SOURCE_DIR}/third_party/cnpy/cnpy.cpp")
# SYSTEM: warnings in third-party code are not this project's to fix.
target_include_directories(bk_cnpy SYSTEM PUBLIC "${PROJECT_SOURCE_DIR}/third_party/cnpy")
target_link_libraries(bk_cnpy PUBLIC ZLIB::ZLIB)

add_library(bk_common STATIC
  src/case.cpp
  src/cli.cpp
  src/driver.cpp
  src/error.cpp
  src/files.cpp
  src/guard.cpp
  src/json.cpp
  src/launch_checks.cpp
  src/npy_io.cpp
  src/power_state.cpp
  src/registry.cpp
  src/tensor.cpp
  src/timer.cpp)
target_include_directories(bk_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# bk_tt's runner is a shared library (backends/tt/CMakeLists.txt), which these static libraries are linked into.
if(BK_TT)
  set_target_properties(bk_common bk_cnpy PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
target_link_libraries(bk_common PRIVATE bk_cnpy ${CMAKE_DL_LIBS})
target_compile_options(bk_common PRIVATE -Wall -Wextra)

# The card's performance state (bk/power_state.h): nvml.h, the header the CUDA toolkit ships, declares the NVML
# functions the reader calls; the library itself, libnvidia-ml.so.1, comes with the driver and is loaded at run time,
# so a runner without it still runs (and records why the state is missing). Without the header the runners read no
# state, and their timing.json says so.
find_package(CUDAToolkit QUIET)
find_path(BK_NVML_INCLUDE_DIR nvml.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
if(BK_NVML_INCLUDE_DIR)
  message(STATUS "nvml.h for the card's performance state: ${BK_NVML_INCLUDE_DIR}")
  target_include_directories(bk_common SYSTEM PRIVATE "${BK_NVML_INCLUDE_DIR}")
  target_compile_definitions(bk_common PRIVATE BK_NVML_H)
else()
  message(STATUS "nvml.h not found (it comes with the CUDA toolkit): the runners will not read the card's state")
endif()

# The guard rules (bk/guard.h) on regions chosen here, without a device.
add_executable(bk_guard_check checks/guard_check.cpp)
target_link_libraries(bk_guard_check PRIVATE bk_common)
target_compile_options(bk_guard_check PRIVATE -Wall -Wextra)
set_target_properties(bk_guard_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/checks")
add_test(NAME bk_guard_check COMMAND bk_guard_check)

# The record of the card's state (bk/power_state.h, power_record) on samples chosen here, without a device.
add_executable(bk_power_record checks/power_record.cpp)
target_link_libraries(bk_power_record PRIVATE bk_common)
target_compile_options(bk_power_record PRIVATE -Wall -Wextra)
set_target_properties(bk_power_record PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/checks")
add_test(NAME bk_power_record COMMAND bk_power_record)
