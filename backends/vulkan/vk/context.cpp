// Derived from Cross-Platform-AI, commit 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051 (MIT License): source, scope and
// modifications in context.h.
#include "vk/context.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <utility>
#include <vector>

#include "bk/error.h"

namespace bk::vk {
namespace {

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
constexpr uint32_t kNvidia = 0x10DE;  // the PCI vendor ID of NVIDIA: the RTX 3090, never a software implementation
constexpr uint32_t kApiVersion = VK_API_VERSION_1_3;

std::string version_text(uint32_t version) {
  return std::to_string(VK_API_VERSION_MAJOR(version)) + "." + std::to_string(VK_API_VERSION_MINOR(version)) + "." +
         std::to_string(VK_API_VERSION_PATCH(version));
}

// driverVersion as NVIDIA encodes it (10 bits major, 8 minor, 8 secondary, 6 tertiary): "580.196.11", the
// version nvidia-smi prints. The device is always NVIDIA's (pick_physical_device).
std::string nvidia_driver_version(uint32_t version) {
  std::string text = std::to_string(version >> 22) + "." + std::to_string((version >> 14) & 0xff) + "." +
                     std::to_string((version >> 6) & 0xff);
  if ((version & 0x3f) != 0) text += "." + std::to_string(version & 0x3f);
  return text;
}

std::string hex(uint32_t value) {
  std::array<char, 16> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), value, 16);
  return "0x" + std::string(text.data(), end);
}

// The names of the bits set in flags, joined by separator, a bit without a name as its hexadecimal value; "none"
// when no bit is set.
std::string flag_names(uint32_t flags, std::initializer_list<std::pair<uint32_t, const char*>> names,
                       std::string_view separator) {
  std::string text;
  for (uint32_t bit = 1; bit != 0; bit <<= 1) {
    if ((flags & bit) == 0) continue;
    std::string name = hex(bit);
    for (const auto& [value, known] : names) {
      if (value == bit) name = known;
    }
    text += (text.empty() ? "" : std::string(separator)) + name;
  }
  return text.empty() ? "none" : text;
}

std::string subgroup_operation_names(::vk::SubgroupFeatureFlags flags) {
  return flag_names(static_cast<uint32_t>(flags),
                    {{VK_SUBGROUP_FEATURE_BASIC_BIT, "basic"},
                     {VK_SUBGROUP_FEATURE_VOTE_BIT, "vote"},
                     {VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, "arithmetic"},
                     {VK_SUBGROUP_FEATURE_BALLOT_BIT, "ballot"},
                     {VK_SUBGROUP_FEATURE_SHUFFLE_BIT, "shuffle"},
                     {VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, "shuffle_relative"},
                     {VK_SUBGROUP_FEATURE_CLUSTERED_BIT, "clustered"},
                     {VK_SUBGROUP_FEATURE_QUAD_BIT, "quad"},
                     {VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV, "partitioned_nv"},
                     // Bits that header version 204 does not name yet; Vulkan 1.4's headers call them
                     // VK_SUBGROUP_FEATURE_ROTATE_BIT and VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT.
                     {0x200, "rotate"},
                     {0x400, "rotate_clustered"}},
                    " ");
}

std::string memory_flag_names(::vk::MemoryPropertyFlags flags) {
  return flag_names(static_cast<uint32_t>(flags),
                    {{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "device_local"},
                     {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "host_visible"},
                     {VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "host_coherent"},
                     {VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "host_cached"},
                     {VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, "lazily_allocated"},
                     {VK_MEMORY_PROPERTY_PROTECTED_BIT, "protected"},
                     {VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD, "device_coherent_amd"},
                     {VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD, "device_uncached_amd"},
                     {VK_MEMORY_PROPERTY_RDMA_CAPABLE_BIT_NV, "rdma_capable_nv"}},
                    "|");
}

std::string queue_flag_names(::vk::QueueFlags flags) {
  return flag_names(static_cast<uint32_t>(flags),
                    {{VK_QUEUE_GRAPHICS_BIT, "graphics"},
                     {VK_QUEUE_COMPUTE_BIT, "compute"},
                     {VK_QUEUE_TRANSFER_BIT, "transfer"},
                     {VK_QUEUE_SPARSE_BINDING_BIT, "sparse_binding"},
                     {VK_QUEUE_PROTECTED_BIT, "protected"}},
                    " ");
}

const char* boolean(bool value) { return value ? "true" : "false"; }

// The shortest text that reads back as value.
std::string number(float value) {
  std::array<char, 32> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), value);
  return std::string(text.data(), end);
}

// The debug messenger's callback: every message goes to the ValidationLog given as user data. Returns VK_FALSE, as
// the specification asks of an application's callback (the call that triggered the message is not aborted).
VKAPI_ATTR VkBool32 VKAPI_CALL report_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void* log) {
  static_cast<ValidationLog*>(log)->report(
      severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "error" : "warning",
      data->pMessageIdName != nullptr ? data->pMessageIdName : "unnamed",
      data->pMessage != nullptr ? data->pMessage : "");
  return VK_FALSE;
}

// The messenger's settings: warnings and errors of the validation and performance types, the types in which the
// validation layer reports problems. Not the general type, which is the loader's own (on this machine, at every
// instance creation, "Failed to CreateInstance in ICD 4. Skipping ICD." for Mesa's virtio driver, which has no
// device to drive: a warning of the general type, reported to a messenger chained into vkCreateInstance and to
// nothing otherwise).
::vk::DebugUtilsMessengerCreateInfoEXT messenger_info(ValidationLog& log) {
  ::vk::DebugUtilsMessengerCreateInfoEXT info{};
  info.messageSeverity =
      ::vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | ::vk::DebugUtilsMessageSeverityFlagBitsEXT::eError;
  info.messageType =
      ::vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation | ::vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance;
  info.pfnUserCallback = report_message;
  info.pUserData = &log;
  return info;
}

// NVIDIA's shader disk cache. By default the driver opens, and creates, cache files of each executable under
// ~/.cache/nvidia/GLCache/ when a device is created (also with no pipeline), and tidies old cache directories there:
// a directory that other programs of the user share. Unless the user set one of the driver's documented variables
// __GL_SHADER_DISK_CACHE (0 off, 1 on) or __GL_SHADER_DISK_CACHE_PATH (the cache's directory), both of which this
// driver also applies to Vulkan, bk_vk turns the cache off in its own environment before the driver is loaded: no
// file is written, and every run compiles its pipelines afresh, outside the timer.
void keep_out_of_the_driver_cache() {
  if (std::getenv("__GL_SHADER_DISK_CACHE") == nullptr && std::getenv("__GL_SHADER_DISK_CACHE_PATH") == nullptr) {
    setenv("__GL_SHADER_DISK_CACHE", "0", 0);
  }
}

std::string no_driver_message() {
  std::string message =
      "no Vulkan device: the Vulkan loader found no driver that can create an instance (vkCreateInstance: "
      "VK_ERROR_INCOMPATIBLE_DRIVER)";
  if (const char* files = std::getenv("VK_ICD_FILENAMES"); files != nullptr) {
    message += "; VK_ICD_FILENAMES is " + quote(files) + ", the only driver manifests the loader reads";
  }
  return message;
}

}  // namespace

void ValidationLog::report(std::string_view severity, std::string_view id, std::string_view message) {
  std::string line = "[validation " + std::string(severity) + "] " + std::string(id) + ": ";
  for (const char c : message) line += c == '\n' || c == '\r' ? ' ' : c;
  std::cerr << line << std::endl;
  ++count_;
}

void ValidationLog::check() {
  if (count_ > 0) {
    reported_ = count_;
    throw Error(std::to_string(count_) + " validation message" + (count_ == 1 ? "" : "s") +
                " above (BK_VK_VALIDATION=1): any validation message ends the run with exit 1");
  }
}

bool validation_requested() {
  const char* value = std::getenv("BK_VK_VALIDATION");
  if (value == nullptr || std::strcmp(value, "") == 0 || std::strcmp(value, "0") == 0) return false;
  if (std::strcmp(value, "1") == 0) return true;
  throw Error("BK_VK_VALIDATION is " + quote(value) + ": set it to 1 to turn validation on, or unset it (or 0)");
}

Context::Context(ValidationLog& log)
    : log_(log), validation_(validation_requested()), context_(&vkGetInstanceProcAddr) {
  keep_out_of_the_driver_cache();
  create_instance();
  pick_physical_device();
  create_device();
}

Context::~Context() {
  try {
    if (*device_) device_.waitIdle();
  } catch (...) {  // a lost device: it is destroyed all the same
  }
}

void Context::create_instance() {
  instance_version_ = context_.enumerateInstanceVersion();
  if (instance_version_ < kApiVersion) {
    throw Error("the Vulkan loader is version " + version_text(instance_version_) + "; bk_vk needs Vulkan 1.3");
  }
  std::vector<const char*> layers, extensions;
  if (validation_) {
    for (const ::vk::LayerProperties& layer : context_.enumerateInstanceLayerProperties()) {
      if (std::strcmp(layer.layerName, kValidationLayer) == 0) layer_ = layer;
    }
    if (!layer_) {
      throw Error(std::string("BK_VK_VALIDATION=1 needs the layer ") + kValidationLayer +
                  ", which the Vulkan loader does not find (Ubuntu: the package vulkan-validationlayers)");
    }
    const auto provided = context_.enumerateInstanceExtensionProperties(std::string(kValidationLayer));
    for (const char* name : {VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME}) {
      bool found = false;
      for (const ::vk::ExtensionProperties& extension : provided) {
        found = found || std::strcmp(extension.extensionName, name) == 0;
      }
      if (!found) throw Error(std::string(kValidationLayer) + " does not provide the instance extension " + name);
      extensions.push_back(name);
    }
    layers.push_back(kValidationLayer);
  }

  ::vk::ApplicationInfo application{};
  application.pApplicationName = "bk_vk";
  application.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
  application.pEngineName = "No Engine";
  application.engineVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
  application.apiVersion = kApiVersion;

  // Synchronisation validation, which this layer leaves off unless asked; and no shader validation cache, which the
  // layer would otherwise write as shader_validation_cache-<uid>.bin into $TMPDIR, or else the system's temporary
  // directory.
  const std::array enables{::vk::ValidationFeatureEnableEXT::eSynchronizationValidation};
  const std::array disables{::vk::ValidationFeatureDisableEXT::eShaderValidationCache};
  ::vk::ValidationFeaturesEXT features{};
  features.enabledValidationFeatureCount = static_cast<uint32_t>(enables.size());
  features.pEnabledValidationFeatures = enables.data();
  features.disabledValidationFeatureCount = static_cast<uint32_t>(disables.size());
  features.pDisabledValidationFeatures = disables.data();
  // Chained into the instance's creation, the messenger also reports the problems of vkCreateInstance and
  // vkDestroyInstance; the one created below reports those of everything between.
  ::vk::DebugUtilsMessengerCreateInfoEXT messenger = messenger_info(log_);
  messenger.pNext = &features;

  ::vk::InstanceCreateInfo create{};
  create.pApplicationInfo = &application;
  create.enabledLayerCount = static_cast<uint32_t>(layers.size());
  create.ppEnabledLayerNames = layers.data();
  create.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
  create.ppEnabledExtensionNames = extensions.data();
  if (validation_) create.pNext = &messenger;
  try {
    instance_ = ::vk::raii::Instance(context_, create);
  } catch (const ::vk::IncompatibleDriverError&) {
    throw Error(no_driver_message());
  }
  if (validation_) messenger_ = ::vk::raii::DebugUtilsMessengerEXT(instance_, messenger_info(log_));
}

void Context::pick_physical_device() {
  std::vector<::vk::raii::PhysicalDevice> devices = instance_.enumeratePhysicalDevices();
  if (devices.empty()) throw Error("no Vulkan device: the Vulkan loader lists no physical device");
  std::string seen;
  for (::vk::raii::PhysicalDevice& candidate : devices) {
    const ::vk::PhysicalDeviceProperties properties = candidate.getProperties();
    seen += std::string(seen.empty() ? "" : "; ") + properties.deviceName.data() + " (vendorID " +
            hex(properties.vendorID) + ", " + ::vk::to_string(properties.deviceType) + ", Vulkan " +
            version_text(properties.apiVersion) + ")";
    if (properties.vendorID != kNvidia || properties.deviceType != ::vk::PhysicalDeviceType::eDiscreteGpu ||
        properties.apiVersion < kApiVersion) {
      continue;
    }
    // A queue family with compute and timestamps; one without graphics (a compute-only family) first.
    const std::vector<::vk::QueueFamilyProperties> families = candidate.getQueueFamilyProperties();
    std::optional<uint32_t> family;
    for (uint32_t index = 0; index < families.size(); ++index) {
      const ::vk::QueueFamilyProperties& properties = families[index];
      if (properties.queueCount == 0 || !(properties.queueFlags & ::vk::QueueFlagBits::eCompute) ||
          properties.timestampValidBits == 0) {
        continue;
      }
      const bool compute_only = !(properties.queueFlags & ::vk::QueueFlagBits::eGraphics);
      if (!family || (compute_only && (families[*family].queueFlags & ::vk::QueueFlagBits::eGraphics))) {
        family = index;
      }
    }
    if (!family) continue;

    physical_device_ = std::move(candidate);
    queue_family_ = *family;
    queue_flags_ = families[*family].queueFlags;
    queue_count_ = families[*family].queueCount;
    timestamp_valid_bits_ = families[*family].timestampValidBits;
    const auto chain =
        physical_device_.getProperties2<::vk::PhysicalDeviceProperties2, ::vk::PhysicalDeviceVulkan11Properties,
                                        ::vk::PhysicalDeviceVulkan13Properties>();
    properties_ = chain.get<::vk::PhysicalDeviceProperties2>().properties;
    subgroup_operations_ = chain.get<::vk::PhysicalDeviceVulkan11Properties>().subgroupSupportedOperations;
    const auto& uuid = chain.get<::vk::PhysicalDeviceVulkan11Properties>().deviceUUID;
    std::copy(uuid.begin(), uuid.end(), device_uuid_.begin());
    subgroup_size_min_ = chain.get<::vk::PhysicalDeviceVulkan13Properties>().minSubgroupSize;
    subgroup_size_max_ = chain.get<::vk::PhysicalDeviceVulkan13Properties>().maxSubgroupSize;
    memory_ = physical_device_.getMemoryProperties();
    return;
  }
  throw Error(
      "no Vulkan device: of the physical devices the Vulkan loader lists, none is an NVIDIA (vendorID 0x10de) "
      "discrete GPU with Vulkan 1.3 and a compute queue family with timestamps: " +
      seen);
}

void Context::create_device() {
  // CONTEXT §7's features: each required, except VK_EXT_shader_atomic_float, enabled when the device has it. And
  // VK_KHR_shader_clock's device clock when the device has it: a shader can read the device's clock (the check
  // runner's shaders that keep the device busy for a time do), and a shader that does not is not affected.
  const auto supported =
      physical_device_.getFeatures2<::vk::PhysicalDeviceFeatures2, ::vk::PhysicalDeviceVulkan11Features,
                                    ::vk::PhysicalDeviceVulkan12Features, ::vk::PhysicalDeviceVulkan13Features>();
  const auto& supported11 = supported.get<::vk::PhysicalDeviceVulkan11Features>();
  const auto& supported12 = supported.get<::vk::PhysicalDeviceVulkan12Features>();
  const auto& supported13 = supported.get<::vk::PhysicalDeviceVulkan13Features>();
  std::string missing;
  for (const auto& [has, name] :
       {std::pair{supported12.shaderFloat16, "shaderFloat16"},
        {supported11.storageBuffer16BitAccess, "storageBuffer16BitAccess"},
        {supported11.uniformAndStorageBuffer16BitAccess, "uniformAndStorageBuffer16BitAccess"},
        {supported11.storagePushConstant16, "storagePushConstant16"},
        {supported13.subgroupSizeControl, "subgroupSizeControl"},
        {supported13.computeFullSubgroups, "computeFullSubgroups"}}) {
    if (!has) missing += std::string(missing.empty() ? "" : ", ") + name;
  }
  if (!missing.empty()) {
    throw Error(std::string(properties_.deviceName.data()) + " lacks the Vulkan features bk_vk enables: " + missing);
  }
  bool shader_clock = false;
  for (const ::vk::ExtensionProperties& extension : physical_device_.enumerateDeviceExtensionProperties()) {
    atomic_float_ =
        atomic_float_ || std::strcmp(extension.extensionName, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) == 0;
    shader_clock = shader_clock || std::strcmp(extension.extensionName, VK_KHR_SHADER_CLOCK_EXTENSION_NAME) == 0;
  }
  if (shader_clock) {
    shader_device_clock_ =
        physical_device_.getFeatures2<::vk::PhysicalDeviceFeatures2, ::vk::PhysicalDeviceShaderClockFeaturesKHR>()
            .get<::vk::PhysicalDeviceShaderClockFeaturesKHR>()
            .shaderDeviceClock;
  }
  if (atomic_float_) {
    atomic_float_features_ =
        physical_device_.getFeatures2<::vk::PhysicalDeviceFeatures2, ::vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>()
            .get<::vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>();
    atomic_float_features_.pNext = nullptr;
  }

  ::vk::StructureChain<::vk::DeviceCreateInfo, ::vk::PhysicalDeviceFeatures2, ::vk::PhysicalDeviceVulkan11Features,
                       ::vk::PhysicalDeviceVulkan12Features, ::vk::PhysicalDeviceVulkan13Features,
                       ::vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT, ::vk::PhysicalDeviceShaderClockFeaturesKHR>
      chain;
  // The Vulkan 1.0 features (robustBufferAccess among them) stay off: run_buffers.h says what that means for an
  // access out of a buffer's range.
  auto& enable11 = chain.get<::vk::PhysicalDeviceVulkan11Features>();
  enable11.storageBuffer16BitAccess = VK_TRUE;
  enable11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
  enable11.storagePushConstant16 = VK_TRUE;
  chain.get<::vk::PhysicalDeviceVulkan12Features>().shaderFloat16 = VK_TRUE;
  auto& enable13 = chain.get<::vk::PhysicalDeviceVulkan13Features>();
  enable13.subgroupSizeControl = VK_TRUE;
  enable13.computeFullSubgroups = VK_TRUE;
  std::vector<const char*> extensions;
  if (atomic_float_) {
    auto& enable_atomic = chain.get<::vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>();
    void* const next = enable_atomic.pNext;
    enable_atomic = atomic_float_features_;  // every atomic float feature the device has
    enable_atomic.pNext = next;
    extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
  } else {
    chain.unlink<::vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>();
  }
  if (shader_device_clock_) {
    chain.get<::vk::PhysicalDeviceShaderClockFeaturesKHR>().shaderDeviceClock = VK_TRUE;
    extensions.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
  } else {
    chain.unlink<::vk::PhysicalDeviceShaderClockFeaturesKHR>();
  }

  // The compute queue, and a second one of the same family when it has one, for the work between launches
  // (backends/vulkan/busy.h): equal priorities.
  const std::array<float, 2> priorities{1.0f, 1.0f};
  ::vk::DeviceQueueCreateInfo queue{};
  queue.queueFamilyIndex = queue_family_;
  queue.queueCount = queue_count_ >= 2 ? 2 : 1;
  queue.pQueuePriorities = priorities.data();
  auto& create = chain.get<::vk::DeviceCreateInfo>();
  create.queueCreateInfoCount = 1;
  create.pQueueCreateInfos = &queue;
  create.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
  create.ppEnabledExtensionNames = extensions.data();
  create.pEnabledFeatures = nullptr;  // PhysicalDeviceFeatures2 in the chain holds them
  device_ = ::vk::raii::Device(physical_device_, create);
  queue_ = ::vk::raii::Queue(device_, queue_family_, 0);
  if (queue_count_ >= 2) busy_queue_ = ::vk::raii::Queue(device_, queue_family_, 1);
  robust_buffer_access_ = chain.get<::vk::PhysicalDeviceFeatures2>().features.robustBufferAccess;
}

uint32_t Context::memory_type(uint32_t allowed, ::vk::MemoryPropertyFlags required,
                              ::vk::MemoryPropertyFlags preferred) const {
  std::optional<uint32_t> found;
  for (uint32_t index = 0; index < memory_.memoryTypeCount; ++index) {
    const ::vk::MemoryPropertyFlags flags = memory_.memoryTypes[index].propertyFlags;
    if ((allowed & (1u << index)) == 0 || (flags & required) != required) continue;
    if ((flags & preferred) == preferred) return index;
    if (!found) found = index;
  }
  if (!found) {
    throw Error("no memory type of " + std::string(properties_.deviceName.data()) + " has " +
                memory_flag_names(required) + " for this buffer (memoryTypeBits " + hex(allowed) + ")");
  }
  return *found;
}

void Context::info(std::ostream& out) const {
  const auto& limits = properties_.limits;
  std::string memory_types;
  for (uint32_t index = 0; index < memory_.memoryTypeCount; ++index) {
    memory_types += (index > 0 ? " " : "") + std::to_string(index) + ":heap" +
                    std::to_string(memory_.memoryTypes[index].heapIndex) + ":" +
                    memory_flag_names(memory_.memoryTypes[index].propertyFlags);
  }
  out << "device_name: " << properties_.deviceName.data() << "\n"
      << "vendor_id: " << hex(properties_.vendorID) << "\n"
      << "driver_version: " << nvidia_driver_version(properties_.driverVersion) << "\n"
      << "api_version: " << version_text(properties_.apiVersion) << "\n"
      << "subgroup_size_min: " << subgroup_size_min_ << "\n"
      << "subgroup_size_max: " << subgroup_size_max_ << "\n"
      << "subgroup_supported_operations: " << subgroup_operation_names(subgroup_operations_) << "\n"
      << "shader_buffer_float32_atomic_add: " << boolean(atomic_float_features_.shaderBufferFloat32AtomicAdd) << "\n"
      << "shader_shared_float32_atomic_add: " << boolean(atomic_float_features_.shaderSharedFloat32AtomicAdd) << "\n"
      << "timestamp_period: " << number(limits.timestampPeriod) << "\n"
      << "timestamp_valid_bits: " << timestamp_valid_bits_ << "\n"
      << "max_compute_work_group_size: " << limits.maxComputeWorkGroupSize[0] << " "
      << limits.maxComputeWorkGroupSize[1] << " " << limits.maxComputeWorkGroupSize[2] << "\n"
      << "max_compute_work_group_invocations: " << limits.maxComputeWorkGroupInvocations << "\n"
      << "max_compute_shared_memory_size: " << limits.maxComputeSharedMemorySize << "\n"
      << "memory_types: " << memory_types << "\n"
      << "compute_queue_family: " << queue_family_ << "\n"
      << "compute_queue_flags: " << queue_flag_names(queue_flags_) << "\n"
      << "compute_queue_count: " << queue_count_ << "\n"
      << "robust_buffer_access: " << boolean(robust_buffer_access_) << "\n"
      << "shader_device_clock: " << boolean(shader_device_clock_) << "\n"
      << "instance_version: " << version_text(instance_version_) << "\n"
      << "validation: " << (validation_ ? "on" : "off") << "\n";
  if (layer_) {
    out << "validation_layer_spec_version: " << version_text(layer_->specVersion) << "\n"
        << "validation_layer_implementation_version: " << layer_->implementationVersion << "\n";
  }
}

}  // namespace bk::vk
