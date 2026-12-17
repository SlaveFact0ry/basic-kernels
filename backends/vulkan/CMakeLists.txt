# bk_vk, the Vulkan runner. So far its shaders; the runner itself (runner.cpp, the wrapper in vk/ and the per-op
# files in host/) is added next.
#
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

# The checks of the compiled modules, after a build: `ctest --preset vulkan`. They use no GPU. For each shader, the
# SPIR-V version word (checks/spirv_version.cmake) and spirv-val (checks/spirv_val.cmake); for the saxpy shader, the
# interface its host file relies on (checks/saxpy_interface.cmake).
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
