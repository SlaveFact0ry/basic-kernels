# BkShaders.cmake: GLSL compute shaders to SPIR-V for bk_vk.
#
# Placeholder: stage S5 adds the glslc shader rule here. The top-level
# CMakeLists.txt includes this file only when BK_VULKAN is ON.

message(FATAL_ERROR
  "BK_VULKAN=ON: the Vulkan shader rule (cmake/BkShaders.cmake) is "
  "implemented in S5. Configure with BK_VULKAN=OFF until then.")
