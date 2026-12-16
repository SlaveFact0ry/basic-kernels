# BkToolchainCheck.cmake: stop configure when the compilers do not match the
# enabled backends.
#
# Compiler combination used by every preset in CMakePresets.json:
#   - C++ compiler clang++-20, for any enabled backend. TT-Metalium is built
#     with clang-20 and libstdc++ 12, and all runners use the same C++ compiler.
#   - CUDA host compiler g++-12, for BK_CUDA. nvcc from CUDA 12.4 rejects
#     clang 18 and newer as a host compiler, and g++-12 uses the same
#     libstdc++ 12 as clang++-20.
#
# Include after project() (the C++ compiler is identified there) and before
# enable_language(CUDA): nvcc reports an unsupported host compiler with an
# error that does not name the cause, and the host compiler cannot be changed
# once CUDA is enabled.

set(_bk_backends "")
foreach(_bk_option IN ITEMS BK_CUDA BK_VULKAN BK_TT)
  if(${_bk_option})
    list(APPEND _bk_backends "${_bk_option}")
  endif()
endforeach()

if(NOT _bk_backends)
  message(STATUS "BkToolchainCheck: no backend enabled, no compiler requirement")
  return()
endif()
list(JOIN _bk_backends ", " _bk_backends_text)

# C++ compiler, as identified by project().
string(REGEX MATCH "^[0-9]+" _bk_cxx_major "${CMAKE_CXX_COMPILER_VERSION}")
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NOT _bk_cxx_major EQUAL 20)
  message(FATAL_ERROR
    "BkToolchainCheck: ${_bk_backends_text} requires the C++ compiler clang++-20 "
    "(Clang 20), but CMAKE_CXX_COMPILER is ${CMAKE_CXX_COMPILER} "
    "(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}). TT-Metalium is "
    "built with clang-20 and libstdc++ 12, and all runners use the same C++ "
    "compiler. Configure with a preset from CMakePresets.json, or set "
    "CMAKE_CXX_COMPILER=clang++-20 in a fresh build directory.")
endif()

if(NOT BK_CUDA)
  message(STATUS "BkToolchainCheck: ${_bk_backends_text} with C++ compiler "
                 "Clang ${CMAKE_CXX_COMPILER_VERSION}")
  return()
endif()

# CUDA host compiler. enable_language(CUDA) takes it from the CUDAHOSTCXX
# environment variable when that is set, otherwise from CMAKE_CUDA_HOST_COMPILER.
if(NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
  set(_bk_host_setting "the CUDAHOSTCXX environment variable")
  set(_bk_host "$ENV{CUDAHOSTCXX}")
else()
  set(_bk_host_setting "CMAKE_CUDA_HOST_COMPILER")
  set(_bk_host "${CMAKE_CUDA_HOST_COMPILER}")
endif()

string(CONCAT _bk_host_hint
  "nvcc from CUDA 12.4 rejects clang 18 and newer as a host compiler, and "
  "g++-12 uses the same libstdc++ 12 as clang++-20. Configure with a preset "
  "from CMakePresets.json, or set CMAKE_CUDA_HOST_COMPILER=g++-12 (and unset "
  "CUDAHOSTCXX) in a fresh build directory.")

if(_bk_host STREQUAL "")
  message(FATAL_ERROR
    "BkToolchainCheck: BK_CUDA requires the CUDA host compiler g++-12 (GCC 12), "
    "but CMAKE_CUDA_HOST_COMPILER is not set, so nvcc would pick its default "
    "host compiler. ${_bk_host_hint}")
endif()

get_filename_component(_bk_host_path "${_bk_host}" PROGRAM)
if(NOT EXISTS "${_bk_host_path}")
  message(FATAL_ERROR
    "BkToolchainCheck: BK_CUDA requires the CUDA host compiler g++-12 (GCC 12), "
    "but ${_bk_host_setting} is '${_bk_host}', which is not a program on PATH. "
    "${_bk_host_hint}")
endif()

# Identify the host compiler by its predefined macros, as CMake does: Clang
# also defines __GNUC__, so __clang__ is tested first.
set(_bk_probe "${CMAKE_BINARY_DIR}/CMakeFiles/BkToolchainCheck/empty.cpp")
file(WRITE "${_bk_probe}" "")
execute_process(
  COMMAND "${_bk_host_path}" -dM -E "${_bk_probe}"
  RESULT_VARIABLE _bk_probe_result
  OUTPUT_VARIABLE _bk_macros
  ERROR_VARIABLE _bk_probe_error)

set(_bk_host_id "unknown")
set(_bk_host_major "")
if(NOT _bk_probe_result EQUAL 0)
  set(_bk_host_id "unknown (preprocessing failed: ${_bk_probe_error})")
elseif(_bk_macros MATCHES "#define __clang_major__ ([0-9]+)")
  set(_bk_host_id "Clang")
  set(_bk_host_major "${CMAKE_MATCH_1}")
elseif(_bk_macros MATCHES "#define __GNUC__ ([0-9]+)")
  set(_bk_host_id "GNU")
  set(_bk_host_major "${CMAKE_MATCH_1}")
endif()

if(NOT _bk_host_id STREQUAL "GNU" OR NOT _bk_host_major EQUAL 12)
  message(FATAL_ERROR
    "BkToolchainCheck: BK_CUDA requires the CUDA host compiler g++-12 (GCC 12), "
    "but ${_bk_host_setting} is '${_bk_host}' (${_bk_host_path}), identified "
    "as ${_bk_host_id} ${_bk_host_major}. ${_bk_host_hint}")
endif()

message(STATUS "BkToolchainCheck: ${_bk_backends_text} with C++ compiler "
               "Clang ${CMAKE_CXX_COMPILER_VERSION} and CUDA host compiler "
               "GCC ${_bk_host_major} (${_bk_host_path})")
