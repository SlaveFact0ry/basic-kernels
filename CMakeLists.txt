# basic-kernels: top-level build.
#
# Every backend is OFF by default. With all of them OFF (preset ref-only) the
# project configures without nvcc, Vulkan or TT-Metalium. Machine-specific
# locations come from environment variables or cache variables, never from
# committed files. CMakePresets.json lists the supported configurations.
cmake_minimum_required(VERSION 3.24)

project(basic-kernels LANGUAGES CXX)

option(BK_CUDA "Build the CUDA runner bk_cuda" OFF)
option(BK_VULKAN "Build the Vulkan runner bk_vk" OFF)
option(BK_TT "Build the TT-Metalium runner bk_tt" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Runners (bk_cuda, bk_vk, bk_tt) are written to <build>/bin/.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Stops configure when the compilers do not match the enabled backends.
# Must come before enable_language(CUDA).
include(BkToolchainCheck)

# The runners' own checks (ctest --preset <preset>).
enable_testing()

# The command line, registry and driver of every runner.
if(BK_CUDA OR BK_VULKAN OR BK_TT)
  add_subdirectory(common)
endif()

if(BK_CUDA)
  enable_language(CUDA)
  add_subdirectory(backends/cuda)
endif()

if(BK_VULKAN)
  include(BkShaders)
  add_subdirectory(backends/vulkan)
endif()

if(BK_TT)
  include(BkTTMetalium)
  add_subdirectory(backends/tt)
endif()
