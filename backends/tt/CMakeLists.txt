# bk_tt, the Tenstorrent runner, on the TT-Metalium build that cmake/BkTTMetalium.cmake found. It is two parts:
# - <build>/bin/bk_tt, the launcher (launcher.cpp): a program without TT library or host file; it sets the TT runtime's
#   environment (op.h) and then loads the runner, since the TT library reads part of that environment while it
#   initialises, before any code of the runner runs;
# - <build>/libexec/libbk_tt_runner.so, the runner (runner.cpp, the TT side in bk_tt_core, the per-op host files): a
#   shared library that links TT::Metalium, loaded by the launcher (dlopen) and entered through bk_tt_main (launch.h).
# The checks' copies of the runner are libraries of the same kind, each with a launcher of its own built from
# launcher.cpp (bk_tt_add_launcher), so that no program here initialises the TT library before the launcher has set
# its environment.
#
# The per-op host files: every <name>.cpp directly in host/ (CONTEXT §3) is a direct source of the runner library, since
# a registration in a static library would be dropped by the linker (common/CMakeLists.txt). host/ is searched again at every
# build (CONFIGURE_DEPENDS), so adding a per-op file needs no change here, and the runner builds while it is empty.
# Any other source file there (another extension, or in a subdirectory) would not be built, and its registrations would
# be missing from `list` without a word, so it stops the configure step, also when it is added after the first
# configure. Headers are not compiled on their own and may be anywhere. The TT kernels (kernels/dataflow/,
# kernels/compute/) are not built here: the TT runtime compiles them when a run builds its programs, from
# BK_TT_KERNEL_DIR.
file(GLOB_RECURSE _bk_tt_seam_files CONFIGURE_DEPENDS LIST_DIRECTORIES false
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/host/*")
set(_bk_tt_op_files "")
set(_bk_tt_unbuilt "")
foreach(_file IN LISTS _bk_tt_seam_files)
  get_filename_component(_extension "${_file}" LAST_EXT)
  string(TOLOWER "${_extension}" _extension)
  if(_file MATCHES "^host/[^/]+\\.cpp$")
    list(APPEND _bk_tt_op_files "${CMAKE_CURRENT_SOURCE_DIR}/${_file}")
  elseif(_extension MATCHES "^\\.(cpp|cc|cxx|c|cu)$")
    list(APPEND _bk_tt_unbuilt "backends/tt/${_file}")
  endif()
endforeach()
if(_bk_tt_unbuilt)
  list(JOIN _bk_tt_unbuilt "\n  " _bk_tt_unbuilt_text)
  message(FATAL_ERROR
    "The TT runner would not build these source files, so their registrations would be missing:\n"
    "  ${_bk_tt_unbuilt_text}\n"
    "It compiles every <name>.cpp directly in backends/tt/host/ (CONTEXT §3: one file per variant, named "
    "op<nn>_<name>_<variant>). Rename or move them; headers (.h, .hpp) may stay anywhere.")
endif()

set(_bk_tt_libexec "${CMAKE_BINARY_DIR}/libexec")
set(_bk_tt_checks "${CMAKE_BINARY_DIR}/checks")

# The TT side shared by the runner and the checks (op.cpp behind op.h, layout.cpp behind layout.h, device.cpp behind
# device.h, buffer.cpp behind buffer.h, iterations.cpp behind iterations.h, run_files.cpp behind run_files.h; a static
# library, which holds no registration), and the runner's own code (runner.cpp, with bk_tt_main), each compiled once for the runner and for the
# copies of it that the checks below build; position-independent, since they end up in shared libraries.
add_library(bk_tt_core STATIC op.cpp layout.cpp device.cpp buffer.cpp iterations.cpp run_files.cpp)
target_include_directories(bk_tt_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(bk_tt_core PUBLIC bk_common TT::Metalium)
target_compile_options(bk_tt_core PRIVATE -Wall -Wextra)
set_target_properties(bk_tt_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(bk_tt_runner_objects OBJECT runner.cpp)
target_link_libraries(bk_tt_runner_objects PUBLIC bk_tt_core)
target_compile_options(bk_tt_runner_objects PRIVATE -Wall -Wextra)
set_target_properties(bk_tt_runner_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)

# bk_tt_add_library(<name> <source>... [KERNEL_DIR <directory>]): a library the launcher loads, in
# <build>/libexec/lib<name>.so. With KERNEL_DIR, the directory OpCtx::kernel_path finds its kernels in
# (kernel_dir.cpp, compiled into this library alone).
function(bk_tt_add_library name)
  cmake_parse_arguments(PARSE_ARGV 1 _arg "" "KERNEL_DIR" "")
  add_library(${name} SHARED ${_arg_UNPARSED_ARGUMENTS})
  if(DEFINED _arg_KERNEL_DIR)
    target_sources(${name} PRIVATE "${PROJECT_SOURCE_DIR}/backends/tt/kernel_dir.cpp")
    target_compile_definitions(${name} PRIVATE "BK_TT_KERNEL_DIR=\"${_arg_KERNEL_DIR}\"")
  endif()
  set_target_properties(${name} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${_bk_tt_libexec}")
endfunction()

bk_tt_add_library(bk_tt_runner ${_bk_tt_op_files} KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(bk_tt_runner PRIVATE bk_tt_runner_objects)

# bk_tt_add_launcher(<name> <library target> <output directory> [ROOT <directory>]): a launcher (launcher.cpp) that loads
# <library target>, with the TT-Metalium checkout ROOT (default BK_TT_ROOT_DEFAULT) as the runtime's root.
function(bk_tt_add_launcher name library directory)
  cmake_parse_arguments(PARSE_ARGV 3 _arg "" "ROOT" "")
  if(NOT DEFINED _arg_ROOT)
    set(_arg_ROOT "${BK_TT_ROOT_DEFAULT}")
  endif()
  add_executable(${name} "${PROJECT_SOURCE_DIR}/backends/tt/launcher.cpp")
  target_compile_definitions(${name} PRIVATE
    "BK_TT_LIBRARY=\"$<TARGET_FILE:${library}>\""
    "BK_TT_ROOT_DEFAULT=\"${_arg_ROOT}\""
    "BK_TT_CACHE_DIR=\"${BK_TT_CACHE_DIR}\""
    "BK_TT_RUNTIME_DIR=\"${BK_TT_RUNTIME_DIR}\"")
  target_link_libraries(${name} PRIVATE ${CMAKE_DL_LIBS})
  target_compile_options(${name} PRIVATE -Wall -Wextra)
  add_dependencies(${name} ${library})
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${directory}")
endfunction()

bk_tt_add_launcher(bk_tt bk_tt_runner "${CMAKE_BINARY_DIR}/bin")

# The checks, after a build: `ctest --test-dir <build>`. They use no device: list and describe read the registrations
# only, and the launcher's checks run a probe in place of the runner.
#
# The registry's start-up checks: a copy of the runner with registrations it must refuse (checks/bad_registrations.cpp)
# exits 1, and bk_tt itself starts and lists.
bk_tt_add_library(bk_tt_bad_registrations_runner checks/bad_registrations.cpp
                  KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(bk_tt_bad_registrations_runner PRIVATE bk_tt_runner_objects)
bk_tt_add_launcher(bk_tt_bad_registrations bk_tt_bad_registrations_runner "${_bk_tt_checks}")
add_test(NAME bk_tt_bad_registrations
  COMMAND "${CMAKE_COMMAND}" -D "RUNNER=$<TARGET_FILE:bk_tt_bad_registrations>"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/bad_registrations.cmake")
add_test(NAME bk_tt_list COMMAND bk_tt list)

# The TT fields of registrations the runner must accept (checks/good_registrations.cpp), as describe prints them, in
# another copy of the runner; tests/test_registry.py also runs its kernels on a case, which the registrations do not
# fit on purpose, for the checks a run makes before the device.
bk_tt_add_library(bk_tt_good_registrations_runner checks/good_registrations.cpp
                  KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(bk_tt_good_registrations_runner PRIVATE bk_tt_runner_objects)
# A VariantInfo written with designated initializers leaves the fields it omits at their defaults, as a host file's
# does (op.h); clang's -Wextra would name every omitted field.
target_compile_options(bk_tt_good_registrations_runner PRIVATE -Wall -Wextra -Wno-missing-designated-field-initializers)
bk_tt_add_launcher(bk_tt_good_registrations bk_tt_good_registrations_runner "${_bk_tt_checks}")
add_test(NAME bk_tt_good_registrations
  COMMAND "${CMAKE_COMMAND}" -D "RUNNER=$<TARGET_FILE:bk_tt_good_registrations>"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/good_registrations.cmake")

# The iteration path's check runner, <build>/checks/bk_tt_iteration_checks (tests/test_runner_iterations.py): a copy of
# the runner with checks/iteration_variants.cpp in place of the per-op files, its kernels in checks/device/ (a
# directory not named kernels, shaders or host: the human-owned places stay as they are).
bk_tt_add_library(bk_tt_iteration_checks_runner checks/iteration_variants.cpp
                  KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/checks/device")
target_link_libraries(bk_tt_iteration_checks_runner PRIVATE bk_tt_runner_objects)
target_compile_options(bk_tt_iteration_checks_runner PRIVATE -Wall -Wextra -Wno-missing-designated-field-initializers)
bk_tt_add_launcher(bk_tt_iteration_checks bk_tt_iteration_checks_runner "${_bk_tt_checks}")

# A registration whose variant is not a name (checks/bad_variant_name.cpp) must fail to compile with one error that
# states the rule. Not part of the build: the test builds it and expects that failure.
add_library(bk_tt_bad_variant_name OBJECT EXCLUDE_FROM_ALL checks/bad_variant_name.cpp)
target_link_libraries(bk_tt_bad_variant_name PRIVATE bk_tt_runner_objects)
add_test(NAME bk_tt_bad_variant_name
  COMMAND "${CMAKE_COMMAND}" -D "BUILD_DIR=${CMAKE_BINARY_DIR}" -D TARGET=bk_tt_bad_variant_name
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/bad_variant_name.cmake")

# The host layout of the device tensors (layout.h) without a device (checks/layout_check.cpp, a library loaded by its
# launcher): tests/test_tt_layout.py compares its tiles with a numpy model of its own; the tests here compare its
# bfloat16 bits and its tiles with TT-Metalium's own conversions.
bk_tt_add_library(bk_tt_layout_check_runner checks/layout_check.cpp)
target_link_libraries(bk_tt_layout_check_runner PRIVATE bk_tt_core)
target_compile_options(bk_tt_layout_check_runner PRIVATE -Wall -Wextra)
bk_tt_add_launcher(bk_tt_layout_check bk_tt_layout_check_runner "${_bk_tt_checks}")
add_test(NAME bk_tt_layout_bf16 COMMAND bk_tt_layout_check bf16)
add_test(NAME bk_tt_layout_tiles COMMAND bk_tt_layout_check tiles)

# The launcher's environment and refusals, on launchers whose library is a probe that prints what it was given
# (checks/env_probe.cpp) and links no TT library, so that no refusal is ever tested with a runner that could use the
# card: one launcher with the configured checkout as its root, one with a root that has no runtime/sfpi.
bk_tt_add_library(bk_tt_env_probe checks/env_probe.cpp)
target_include_directories(bk_tt_env_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(bk_tt_env_probe PRIVATE -Wall -Wextra)
bk_tt_add_launcher(bk_tt_launch_probe bk_tt_env_probe "${_bk_tt_checks}")
set(_bk_tt_root_without_sfpi "${CMAKE_CURRENT_BINARY_DIR}/root_without_sfpi")
file(MAKE_DIRECTORY "${_bk_tt_root_without_sfpi}/runtime")
bk_tt_add_launcher(bk_tt_launch_without_sfpi bk_tt_env_probe "${_bk_tt_checks}" ROOT "${_bk_tt_root_without_sfpi}")

# What the launcher sets, for run and for the other commands (checks/launch_environment.cmake).
add_test(NAME bk_tt_launch_environment
  COMMAND "${CMAKE_COMMAND}" -D "LAUNCHER=$<TARGET_FILE:bk_tt_launch_probe>" -D "ROOT=${BK_TT_ROOT_DEFAULT}"
          -D "CACHE_DIR=${BK_TT_CACHE_DIR}" -D "RUNTIME_DIR=${BK_TT_RUNTIME_DIR}"
          -D "SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/launch_scratch"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/launch_environment.cmake")

# What it refuses (checks/launch_refused.cmake): exit 1 with the reason, the probe never started.
add_test(NAME bk_tt_launch_refuses_tdp_limit
  COMMAND "${CMAKE_COMMAND}" -D "LAUNCHER=$<TARGET_FILE:bk_tt_launch_probe>" -D "SET=TT_METAL_TDP_LIMIT_WATTS=300"
          -D "SAYS=TT_METAL_TDP_LIMIT_WATTS is set" -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/launch_refused.cmake")
add_test(NAME bk_tt_launch_refuses_an_empty_tdp_limit
  COMMAND "${CMAKE_COMMAND}" -D "LAUNCHER=$<TARGET_FILE:bk_tt_launch_probe>" -D "SET=TT_METAL_TDP_LIMIT_WATTS="
          -D "SAYS=TT_METAL_TDP_LIMIT_WATTS is set" -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/launch_refused.cmake")
add_test(NAME bk_tt_launch_refuses_another_root
  COMMAND "${CMAKE_COMMAND}" -D "LAUNCHER=$<TARGET_FILE:bk_tt_launch_probe>"
          -D "SET=TT_METAL_RUNTIME_ROOT=${_bk_tt_root_without_sfpi}"
          -D "SAYS=TT_METAL_RUNTIME_ROOT is '.*', not the TT-Metalium checkout"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/launch_refused.cmake")
add_test(NAME bk_tt_launch_refuses_a_root_without_sfpi
  COMMAND "${CMAKE_COMMAND}" -D "LAUNCHER=$<TARGET_FILE:bk_tt_launch_without_sfpi>" -D "SAYS=has no runtime/sfpi"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/launch_refused.cmake")
