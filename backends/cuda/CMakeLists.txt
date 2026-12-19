# bk_cuda, the CUDA runner.
#
# The per-op files: every <name>.cu directly in host/ or kernels/ (CONTEXT §3) is a direct source of the
# executable, since a registration in a library would be dropped by the linker (common/CMakeLists.txt). The two
# directories are searched again at every build (CONFIGURE_DEPENDS), so adding a per-op file needs no change here,
# and the runner builds while both are empty. Any other source file there (another extension, or in a
# subdirectory) would not be built, and its registrations would be missing from `list` without a word, so it stops
# the configure step, also when it is added after the first configure. Headers are not compiled on their own and
# may be anywhere.
file(GLOB_RECURSE _bk_cuda_seam_files CONFIGURE_DEPENDS LIST_DIRECTORIES false
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/host/*"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*")
set(_bk_cuda_op_files "")
set(_bk_cuda_unbuilt "")
foreach(_file IN LISTS _bk_cuda_seam_files)
  get_filename_component(_extension "${_file}" LAST_EXT)
  string(TOLOWER "${_extension}" _extension)
  if(_file MATCHES "^(host|kernels)/[^/]+\\.cu$")
    list(APPEND _bk_cuda_op_files "${CMAKE_CURRENT_SOURCE_DIR}/${_file}")
  elseif(_extension MATCHES "^\\.(cu|cpp|cc|cxx|c)$")
    list(APPEND _bk_cuda_unbuilt "backends/cuda/${_file}")
  endif()
endforeach()
if(_bk_cuda_unbuilt)
  list(JOIN _bk_cuda_unbuilt "\n  " _bk_cuda_unbuilt_text)
  message(FATAL_ERROR
    "The CUDA runner would not build these source files, so their registrations would be missing:\n"
    "  ${_bk_cuda_unbuilt_text}\n"
    "It compiles every <name>.cu directly in backends/cuda/host/ and backends/cuda/kernels/ (CONTEXT §3: one file "
    "per variant, named op<nn>_<name>_<variant>). Rename or move them; headers (.h, .hpp, .cuh) may stay anywhere.")
endif()

# The runner (runner.cu, device.cu, and op.cu behind op.h), compiled once for bk_cuda and for the copies of it that
# the checks below build.
add_library(bk_cuda_runner OBJECT runner.cu device.cu op.cu)
target_include_directories(bk_cuda_runner PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(bk_cuda_runner PUBLIC bk_common)
target_compile_options(bk_cuda_runner PRIVATE "-Xcompiler=-Wall,-Wextra")

add_executable(bk_cuda ${_bk_cuda_op_files})
target_link_libraries(bk_cuda PRIVATE bk_cuda_runner)
set_target_properties(bk_cuda PROPERTIES LINKER_LANGUAGE CUDA)

# The registry's start-up checks: bk_cuda with registrations it must refuse (checks/bad_registrations.cu) exits 1,
# and bk_cuda itself starts. Run with `ctest --preset cuda`, which opens no device.
add_executable(bk_cuda_bad_registrations checks/bad_registrations.cu)
target_link_libraries(bk_cuda_bad_registrations PRIVATE bk_cuda_runner)
set_target_properties(bk_cuda_bad_registrations PROPERTIES
  LINKER_LANGUAGE CUDA
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/checks")
add_test(NAME bk_cuda_bad_registrations
  COMMAND "${CMAKE_COMMAND}" -D "RUNNER=$<TARGET_FILE:bk_cuda_bad_registrations>"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/bad_registrations.cmake")
add_test(NAME bk_cuda_list COMMAND bk_cuda list)

# Kernel variants that break the iteration path's contract on purpose (checks/iteration_variants.cu), in another
# copy of bk_cuda: tests/test_runner_iterations.py runs it as <build>/checks/bk_cuda_iteration_checks.
add_executable(bk_cuda_iteration_checks checks/iteration_variants.cu)
target_link_libraries(bk_cuda_iteration_checks PRIVATE bk_cuda_runner)
set_target_properties(bk_cuda_iteration_checks PROPERTIES
  LINKER_LANGUAGE CUDA
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/checks")

# A registration whose variant is not a name (checks/bad_variant_name.cu) must fail to compile with one error that
# states the rule. Not part of the build: the test builds it and expects that failure.
add_library(bk_cuda_bad_variant_name OBJECT EXCLUDE_FROM_ALL checks/bad_variant_name.cu)
target_link_libraries(bk_cuda_bad_variant_name PRIVATE bk_cuda_runner)
add_test(NAME bk_cuda_bad_variant_name
  COMMAND "${CMAKE_COMMAND}" -D "BUILD_DIR=${CMAKE_BINARY_DIR}" -D TARGET=bk_cuda_bad_variant_name
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/bad_variant_name.cmake")
