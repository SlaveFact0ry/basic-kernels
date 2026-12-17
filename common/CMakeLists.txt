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
  src/registry.cpp
  src/tensor.cpp
  src/timer.cpp)
target_include_directories(bk_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(bk_common PRIVATE bk_cnpy)
target_compile_options(bk_common PRIVATE -Wall -Wextra)
