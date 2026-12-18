// Vulkan-Hpp's RAII header as every file of bk_vk includes it.
//
// The headers are the system's (Vulkan-Hpp 1.3.204, VK_HEADER_VERSION 204; cmake/BkShaders.cmake pins them), and
// so is the loader: backends/vulkan/CMakeLists.txt links it and sets VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL=0, so
// that vk::raii::Context is given vkGetInstanceProcAddr of the linked loader (Context, vk/context.cpp) instead of
// opening a libvulkan.so of its own with dlopen. The loader that runs is still the libvulkan.so.1 that the dynamic
// linker finds; `bk_vk info` prints its version (instance_version).
//
// Inside namespace bk::vk the name vk is that namespace, so the code there names Vulkan-Hpp as ::vk.
#pragma once

// Before vulkan_raii.hpp: version 204 calls std::exchange without including <utility>, which neither clang++-20 nor
// g++-12 with libstdc++ 12 then finds.
#include <utility>
#include <vulkan/vulkan_raii.hpp>

static_assert(VK_HEADER_VERSION >= 204, "bk_vk is written against Vulkan-Hpp 1.3.204 or newer");
