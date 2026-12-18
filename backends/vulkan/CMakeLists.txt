# bk_vk, the Vulkan runner: the wrapper in vk/, the runner (runner.cpp, run_buffers.cpp), the per-op host files in
# host/ and the shaders in shaders/.
#
# The per-op host files: every <name>.cpp directly in host/ (CONTEXT §3) is a direct source of the executable, since a
# registration in a library would be dropped by the linker (common/CMakeLists.txt). host/ is searched again at every
# build (CONFIGURE_DEPENDS), so adding a per-op file needs no change here, and the runner builds while it is empty.
# Any other source file there (another extension, or in a subdirectory) would not be built, and its registrations
# would be missing from `list` without a word, so it stops the configure step, also when it is added after the first
# configure. Headers are not compiled on their own and may be anywhere.
file(GLOB_RECURSE _bk_vk_seam_files CONFIGURE_DEPENDS LIST_DIRECTORIES false
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/host/*")
set(_bk_vk_op_files "")
set(_bk_vk_unbuilt "")
foreach(_file IN LISTS _bk_vk_seam_files)
  get_filename_component(_extension "${_file}" LAST_EXT)
  string(TOLOWER "${_extension}" _extension)
  if(_file MATCHES "^host/[^/]+\\.cpp$")
    list(APPEND _bk_vk_op_files "${CMAKE_CURRENT_SOURCE_DIR}/${_file}")
  elseif(_extension MATCHES "^\\.(cpp|cc|cxx|c|cu)$")
    list(APPEND _bk_vk_unbuilt "backends/vulkan/${_file}")
  endif()
endforeach()
if(_bk_vk_unbuilt)
  list(JOIN _bk_vk_unbuilt "\n  " _bk_vk_unbuilt_text)
  message(FATAL_ERROR
    "The Vulkan runner would not build these source files, so their registrations would be missing:\n"
    "  ${_bk_vk_unbuilt_text}\n"
    "It compiles every <name>.cpp directly in backends/vulkan/host/ (CONTEXT §3: one file per variant, named "
    "op<nn>_<name>_<variant>). Rename or move them; headers (.h, .hpp) may stay anywhere.")
endif()

# The shaders: every <name>.comp directly in shaders/ (CONTEXT §3) is compiled to BK_VK_SHADER_DIR/<name>.spv by the
# rule of cmake/BkShaders.cmake, in the target bk_vk_shaders, part of the default build. shaders/ is searched again at
# every build, so adding a shader needs no change here; a file there that the rule would not compile stops the
# configure step (the rule says which). bk_vk gets BK_VK_SHADER_DIR as a compile definition and depends on
# bk_vk_shaders.
set(BK_VK_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
bk_add_shader_target(bk_vk_shaders
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
  OUTPUT_DIR "${BK_VK_SHADER_DIR}"
  NAMES_VAR _bk_vk_shaders)

# The wrapper (vk/, derived from the Cross-Platform-AI tutorial: THIRD_PARTY_NOTICES.md), on the system's Vulkan
# headers and loader that cmake/BkShaders.cmake found. The loader is linked, and Vulkan-Hpp is given its
# vkGetInstanceProcAddr rather than opening a libvulkan.so of its own (vk/vulkan.h).
add_library(bk_vk_wrapper STATIC vk/buffer.cpp vk/cmd.cpp vk/context.cpp vk/submit.cpp)
target_include_directories(bk_vk_wrapper PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(bk_vk_wrapper PUBLIC VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL=0)
target_link_libraries(bk_vk_wrapper PUBLIC bk_common Vulkan::Vulkan)
target_compile_options(bk_vk_wrapper PRIVATE -Wall -Wextra)

# The runner (runner.cpp, run_buffers.cpp), compiled once for bk_vk and for the copies of it that the checks below
# build.
add_library(bk_vk_runner OBJECT runner.cpp run_buffers.cpp)
target_link_libraries(bk_vk_runner PUBLIC bk_vk_wrapper)
target_compile_definitions(bk_vk_runner PUBLIC "BK_VK_SHADER_DIR=\"${BK_VK_SHADER_DIR}\"")
target_compile_options(bk_vk_runner PRIVATE -Wall -Wextra)

add_executable(bk_vk ${_bk_vk_op_files})
target_link_libraries(bk_vk PRIVATE bk_vk_runner)
add_dependencies(bk_vk bk_vk_shaders)

# The checks, after a build: `ctest --preset vulkan`. They use no GPU.
#
# The registry's start-up checks: bk_vk with registrations it must refuse (checks/bad_registrations.cpp) exits 1, and
# bk_vk itself starts and lists.
add_executable(bk_vk_bad_registrations checks/bad_registrations.cpp)
target_link_libraries(bk_vk_bad_registrations PRIVATE bk_vk_runner)
set_target_properties(bk_vk_bad_registrations PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/checks")
add_test(NAME bk_vk_bad_registrations
  COMMAND "${CMAKE_COMMAND}" -D "RUNNER=$<TARGET_FILE:bk_vk_bad_registrations>"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/bad_registrations.cmake")
add_test(NAME bk_vk_list COMMAND bk_vk list)

# A registration whose variant is not a name (checks/bad_variant_name.cpp) must fail to compile with one error that
# states the rule. Not part of the build: the test builds it and expects that failure.
add_library(bk_vk_bad_variant_name OBJECT EXCLUDE_FROM_ALL checks/bad_variant_name.cpp)
target_link_libraries(bk_vk_bad_variant_name PRIVATE bk_vk_runner)
add_test(NAME bk_vk_bad_variant_name
  COMMAND "${CMAKE_COMMAND}" -D "BUILD_DIR=${CMAKE_BINARY_DIR}" -D TARGET=bk_vk_bad_variant_name
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/bad_variant_name.cmake")

# For each shader, the SPIR-V version word (checks/spirv_version.cmake) and spirv-val (checks/spirv_val.cmake); for
# the saxpy shader, the interface its host file relies on (checks/saxpy_interface.cmake).
foreach(_name IN LISTS _bk_vk_shaders)
  add_test(NAME bk_vk_spirv_version.${_name}
    COMMAND "${CMAKE_COMMAND}" -D "MODULE=${BK_VK_SHADER_DIR}/${_name}.spv"
            -D "VERSION_WORD=${BK_SHADER_SPIRV_VERSION_WORD}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/spirv_version.cmake")
  add_test(NAME bk_vk_spirv_val.${_name}
    COMMAND "${CMAKE_COMMAND}" -D "SPIRV_VAL=${BK_SPIRV_VAL_EXECUTABLE}" -D "TARGET_ENV=${BK_SHADER_TARGET_ENV}"
            -D "MODULE=${BK_VK_SHADER_DIR}/${_name}.spv"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/spirv_val.cmake")
endforeach()
add_test(NAME bk_vk_saxpy_interface
  COMMAND "${CMAKE_COMMAND}" -D "SPIRV_DIS=${BK_SPIRV_DIS_EXECUTABLE}"
          -D "MODULE=${BK_VK_SHADER_DIR}/op00_saxpy_naive.spv"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/checks/saxpy_interface.cmake")

# The validation switch (BK_VK_VALIDATION=1): a sequence with a read-after-write hazard on purpose, which the layer
# must report (checks/validation_hazard.cpp). It uses the GPU, so it is not a ctest test: tests/test_vk_info.py runs
# it as <build>/checks/bk_vk_validation_check, after the session's device check.
add_executable(bk_vk_validation_check checks/validation_hazard.cpp)
target_link_libraries(bk_vk_validation_check PRIVATE bk_vk_wrapper)
target_compile_options(bk_vk_validation_check PRIVATE -Wall -Wextra)
set_target_properties(bk_vk_validation_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/checks")
