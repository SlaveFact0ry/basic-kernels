# BkTTMetalium.cmake: TT-Metalium for bk_tt, from a TT-Metalium checkout and its build that other projects share.
# Both are only read: nothing here builds, changes or writes into them.
#
# The checkout is $TT_METAL_HOME at the first configure, kept in the cache as BK_TT_METAL_HOME, so that a later
# re-configure (a build that finds a new host file) works without the variable; a different $TT_METAL_HOME at a later
# configure stops it (configure a fresh build directory instead). Its build is BK_TT_METAL_BUILD_DIR (default
# <checkout>/build). The checkout's HEAD must be BK_TT_METAL_COMMIT, the commit this harness is checked against.
#
# find_package(TT-Metalium) finds that build only with both TT-Metalium_DIR (<build>/lib/cmake/tt-metalium) and
# <build> first in CMAKE_PREFIX_PATH: with the prefix path alone it takes the stray tt-metalium-config.cmake at the
# root of the build, and with the directory alone the dependencies (nlohmann_json, umd) come from other installations
# on the search path, if at all.
#
# Defines, for backends/tt/CMakeLists.txt (absolute paths, which stay in the build directory):
#   BK_TT_ROOT_DEFAULT  the checkout: the TT runtime's root (TT_METAL_RUNTIME_ROOT) for bk_tt
#   BK_TT_CACHE_DIR     <this build>/tt-cache: the TT runtime's kernel cache (TT_METAL_CACHE) for bk_tt
#   BK_TT_RUNTIME_DIR   <repository>/out/bk_tt_runtime: bk_tt's temporary files (TMPDIR) and the profiler files of its
#                       commands other than run
# and the imported target TT::Metalium.

set(BK_TT_METAL_COMMIT "8b98410e730bb504fea43a88609756e34821d91d" CACHE STRING
  "The TT-Metalium commit this harness is checked against; configure stops when the checkout is at another one")

if(NOT DEFINED CACHE{BK_TT_METAL_HOME})
  if("$ENV{TT_METAL_HOME}" STREQUAL "")
    message(FATAL_ERROR
      "BK_TT=ON: set the environment variable TT_METAL_HOME to the TT-Metalium checkout (at commit "
      "${BK_TT_METAL_COMMIT}, built under <checkout>/build), or pass -DBK_TT_METAL_HOME=<checkout>.")
  endif()
  set(BK_TT_METAL_HOME "$ENV{TT_METAL_HOME}" CACHE PATH
    "The TT-Metalium checkout (TT_METAL_HOME at the first configure)")
elseif(NOT "$ENV{TT_METAL_HOME}" STREQUAL "" AND NOT "$ENV{TT_METAL_HOME}" STREQUAL "${BK_TT_METAL_HOME}")
  message(FATAL_ERROR
    "TT_METAL_HOME is '$ENV{TT_METAL_HOME}', but this build directory was configured with the TT-Metalium checkout "
    "'${BK_TT_METAL_HOME}' (BK_TT_METAL_HOME). Configure a fresh build directory for another checkout.")
endif()
set(BK_TT_METAL_BUILD_DIR "${BK_TT_METAL_HOME}/build" CACHE PATH "The TT-Metalium build bk_tt links")

# The commit, read without taking a lock or writing anything in the checkout.
find_package(Git REQUIRED QUIET)
execute_process(
  COMMAND "${GIT_EXECUTABLE}" --no-optional-locks -C "${BK_TT_METAL_HOME}" rev-parse HEAD
  RESULT_VARIABLE _bk_tt_git_result
  OUTPUT_VARIABLE _bk_tt_commit
  ERROR_VARIABLE _bk_tt_git_error
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _bk_tt_git_result EQUAL 0)
  message(FATAL_ERROR
    "Cannot read the commit of the TT-Metalium checkout '${BK_TT_METAL_HOME}' (git rev-parse HEAD): "
    "${_bk_tt_git_error}")
endif()
if(NOT _bk_tt_commit STREQUAL BK_TT_METAL_COMMIT)
  message(FATAL_ERROR
    "TT-Metalium commit mismatch: the checkout '${BK_TT_METAL_HOME}' is at ${_bk_tt_commit}, but this harness is "
    "checked against ${BK_TT_METAL_COMMIT} (BK_TT_METAL_COMMIT). Use a checkout at that commit; the harness never "
    "moves or rebuilds the shared one.")
endif()

set(TT-Metalium_DIR "${BK_TT_METAL_BUILD_DIR}/lib/cmake/tt-metalium")
list(PREPEND CMAKE_PREFIX_PATH "${BK_TT_METAL_BUILD_DIR}")
find_package(TT-Metalium REQUIRED)
message(STATUS "TT-Metalium ${TT-Metalium_VERSION} at commit ${_bk_tt_commit}: ${BK_TT_METAL_BUILD_DIR}")

set(BK_TT_ROOT_DEFAULT "${BK_TT_METAL_HOME}")
set(BK_TT_CACHE_DIR "${CMAKE_BINARY_DIR}/tt-cache")
set(BK_TT_RUNTIME_DIR "${PROJECT_SOURCE_DIR}/out/bk_tt_runtime")
