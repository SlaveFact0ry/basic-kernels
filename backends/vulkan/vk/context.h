// The Vulkan context of one command of bk_vk: the instance (with the validation layer when BK_VK_VALIDATION=1), the
// RTX 3090 and its compute queue, the logical device with the features CONTEXT §7 lists, and the facts `bk_vk info`
// prints.
//
// Derived from Cross-Platform-AI (https://github.com/Pseudo-Lab/Cross-Platform-AI), commit
// 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051, MIT License (THIRD_PARTY_NOTICES.md): the ComputeApplication class of
// examples/13-multiple-dispatches/main.cpp, whose multiple-dispatch structure the chapter's README code blocks
// describe. This file takes its createInstance, makeDebugMessengerCreateInfo, setupDebugMessenger, debugCallback,
// checkValidationLayerSupport, pickPhysicalDevice, findComputeQueueFamily, createLogicalDevice and findMemoryType.
// Modifications: split out of the class into this module and restyled; errors are exceptions (bk::Error) instead of
// messages and false; the loader is the linked one (vk/vulkan.h); the validation layer, the debug messenger and
// synchronisation validation only when BK_VK_VALIDATION=1 (the original always enables the layer), with the layer's
// shader validation cache disabled, messages of the validation and performance types only, each counted
// (ValidationLog); the device is chosen by vendor ID 0x10DE, discrete type, API version 1.3 and a compute queue
// family with timestamps, a compute-only family preferred (the original takes the first device with Vulkan 1.3 and
// any compute family); the logical device enables shaderFloat16, 16-bit storage, subgroup size control and, when
// supported, VK_EXT_shader_atomic_float and VK_KHR_shader_clock's device clock (the original enables no feature);
// memory types can be preferred, not only required; NVIDIA's shader disk cache is off unless the user sets it up
// (context.cpp); the device facts of `bk_vk info` are new.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>

#include "bk/power_state.h"
#include "vk/vulkan.h"

namespace bk::vk {

// The validation messages of one process. With BK_VK_VALIDATION=1 the Vulkan validation layer reports each problem
// it finds (synchronisation hazards included) through the debug messenger of a Context, which writes it to stderr as
// one line and counts it here. A ValidationLog must outlive every Context that reports to it: the layer can report
// up to the destruction of the instance.
class ValidationLog {
 public:
  // Writes "[validation <severity>] <id>: <message>" to stderr, the message on one line, and counts it.
  void report(std::string_view severity, std::string_view id, std::string_view message);

  size_t count() const { return count_; }

  // Throws bk::Error when a message was reported: any validation message ends the run with exit 1. The error is
  // then the run's, and reported() true, so that it is printed once.
  void check();

  // Whether check() has thrown for the messages counted so far.
  bool reported() const { return reported_ == count_; }

 private:
  std::atomic<size_t> count_{0};
  size_t reported_ = 0;  // the count when check() last threw
};

// BK_VK_VALIDATION: "1" turns validation on; unset, empty or "0" leaves it off (the layer is not loaded); any other
// value is an error, so that a misspelt switch is not taken for off.
bool validation_requested();

class Context {
 public:
  // Opens the device of a command: the instance, the physical device (the first that meets the criteria above, in
  // the order the loader lists them), the logical device and its compute queue. Throws bk::Error naming what is
  // missing, "no Vulkan device: ..." when no driver or no device qualifies.
  explicit Context(ValidationLog& log);

  // Waits for the device to finish its work, then destroys the device and the instance.
  ~Context();

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  const ::vk::raii::Device& device() const { return device_; }
  const ::vk::raii::Queue& queue() const { return queue_; }
  // The second queue of the compute queue's family, for the work between launches (backends/vulkan/busy.h); a null
  // handle when the family has one queue.
  const ::vk::raii::Queue& busy_queue() const { return busy_queue_; }
  uint32_t queue_family() const { return queue_family_; }
  const ::vk::PhysicalDeviceLimits& limits() const { return properties_.limits; }
  uint32_t timestamp_valid_bits() const { return timestamp_valid_bits_; }
  // The UUID of the physical device (VkPhysicalDeviceVulkan11Properties::deviceUUID), NVML's too (bk/power_state.h).
  const DeviceUuid& device_uuid() const { return device_uuid_; }
  uint32_t subgroup_size_min() const { return subgroup_size_min_; }
  uint32_t subgroup_size_max() const { return subgroup_size_max_; }

  // The index of a memory type that `allowed` (a resource's memoryTypeBits) admits and that has every flag of
  // `required`; among those, the first that also has every flag of `preferred`, else the first. bk::Error if none.
  uint32_t memory_type(uint32_t allowed, ::vk::MemoryPropertyFlags required,
                       ::vk::MemoryPropertyFlags preferred = {}) const;

  // The device facts of `bk_vk info`, one "key: value" line each.
  void info(std::ostream& out) const;

 private:
  void create_instance();
  void pick_physical_device();
  void create_device();

  ValidationLog& log_;
  bool validation_;
  ::vk::raii::Context context_;
  uint32_t instance_version_ = 0;
  std::optional<::vk::LayerProperties> layer_;  // the validation layer, when on
  ::vk::raii::Instance instance_ = nullptr;
  ::vk::raii::DebugUtilsMessengerEXT messenger_ = nullptr;
  ::vk::raii::PhysicalDevice physical_device_ = nullptr;
  ::vk::PhysicalDeviceProperties properties_;
  ::vk::PhysicalDeviceMemoryProperties memory_;
  uint32_t subgroup_size_min_ = 0, subgroup_size_max_ = 0;
  DeviceUuid device_uuid_{};
  ::vk::SubgroupFeatureFlags subgroup_operations_;
  uint32_t queue_family_ = 0;
  ::vk::QueueFlags queue_flags_;
  uint32_t timestamp_valid_bits_ = 0;
  bool atomic_float_ = false;  // VK_EXT_shader_atomic_float supported, so enabled
  ::vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_features_;
  bool robust_buffer_access_ = false;  // as enabled in the logical device
  bool shader_device_clock_ = false;   // VK_KHR_shader_clock's shaderDeviceClock, enabled when supported
  ::vk::raii::Device device_ = nullptr;
  ::vk::raii::Queue queue_ = nullptr;
  ::vk::raii::Queue busy_queue_ = nullptr;
  uint32_t queue_count_ = 0;  // of the compute queue's family
};

}  // namespace bk::vk
