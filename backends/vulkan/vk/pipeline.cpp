// Derived from Cross-Platform-AI, commit 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051 (MIT License): source, scope and
// modifications in pipeline.h.
#include "vk/pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>

#include "bk/error.h"
#include "bk/registry.h"
#include "vk/context.h"

namespace bk::vk {
namespace {

// SPIR-V (the specification's numbers): the opcodes, decorations, built-ins and execution modes read here.
constexpr uint32_t kMagic = 0x07230203;
constexpr uint32_t kOpEntryPoint = 15, kOpExecutionMode = 16, kOpTypeBool = 20, kOpTypeInt = 21, kOpTypeFloat = 22,
                   kOpConstant = 43, kOpConstantComposite = 44, kOpSpecConstantTrue = 48, kOpSpecConstantFalse = 49,
                   kOpSpecConstant = 50, kOpSpecConstantComposite = 51, kOpFunction = 54, kOpFunctionEnd = 56,
                   kOpDecorate = 71, kOpExecutionModeId = 331;
constexpr uint32_t kSpecId = 1, kBuiltIn = 11, kBinding = 33, kDescriptorSet = 34, kWorkgroupSize = 25;
constexpr uint32_t kGLCompute = 5, kLocalSize = 17, kLocalSizeId = 38;

std::vector<std::filesystem::path>& directories() {
  static std::vector<std::filesystem::path> registered;
  return registered;
}

std::string type_name(int type) {
  switch (type) {
    case 0:
      return "int";
    case 1:
      return "uint";
    case 2:
      return "float";
    default:
      return "bool";
  }
}

// The path of <shader>.spv in the one shader directory that holds it.
std::filesystem::path module_path(const std::string& shader) {
  if (!is_name(shader)) throw Error("shader " + quote(shader) + ": not a name of letters, digits and _");
  std::vector<std::filesystem::path> found;
  std::string searched;
  for (const std::filesystem::path& directory : directories()) {
    searched += (searched.empty() ? "" : ", ") + directory.string();
    if (std::filesystem::is_regular_file(directory / (shader + ".spv"))) found.push_back(directory / (shader + ".spv"));
  }
  if (found.empty()) {
    throw Error("shader " + quote(shader) + ": no " + shader + ".spv in " + searched + " (the build compiles " +
                "backends/vulkan/shaders/<name>.comp to <name>.spv)");
  }
  if (found.size() > 1) throw Error("shader " + quote(shader) + ": " + shader + ".spv is in more than one directory");
  return found[0];
}

// The bits of a value for a constant of type, from the host file's value (SpecValue).
std::optional<uint32_t> host_bits(const SpecValue& value, int type) {
  if (const auto* u = std::get_if<uint32_t>(&value)) {
    if (type == 1) return *u;
    if (type == 0 && *u <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) return *u;
  } else if (const auto* i = std::get_if<int32_t>(&value)) {
    if (type == 0) return static_cast<uint32_t>(*i);
    if (type == 1 && *i >= 0) return static_cast<uint32_t>(*i);
  } else if (const auto* f = std::get_if<float>(&value)) {
    if (type == 2) return std::bit_cast<uint32_t>(*f);
  } else if (const auto* b = std::get_if<bool>(&value)) {
    if (type == 3) return *b ? 1u : 0u;
  }
  return std::nullopt;
}

// The bits of --spec's text for a constant of type; nullopt when the text is not a value of it.
std::optional<uint32_t> parse_bits(const std::string& text, int type) {
  const char* end = text.data() + text.size();
  if (type == 3) {
    if (text == "true") return 1u;
    if (text == "false") return 0u;
    return std::nullopt;
  }
  if (type == 2) {
    float value = 0;
    const auto [last, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc() || last != end || !std::isfinite(value)) return std::nullopt;
    return std::bit_cast<uint32_t>(value);
  }
  int64_t value = 0;
  const auto [last, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc() || last != end || text.front() == '+') return std::nullopt;
  if (type == 1 && (value < 0 || value > std::numeric_limits<uint32_t>::max())) return std::nullopt;
  if (type == 0 && (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(value);
}

// A value as timing.json writes it.
std::string json_value(uint32_t bits, int type) {
  switch (type) {
    case 0:
      return std::to_string(static_cast<int32_t>(bits));
    case 1:
      return std::to_string(bits);
    case 2: {
      std::array<char, 32> text{};
      const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), std::bit_cast<float>(bits));
      return std::string(text.data(), end);
    }
    default:
      return bits != 0 ? "true" : "false";
  }
}

}  // namespace

std::vector<uint32_t> read_module_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw Error(path.string() + ": cannot be opened");
  const std::streamsize bytes = file.tellg();
  if (bytes < 20 || bytes % 4 != 0) {
    throw Error(path.string() + ": not a SPIR-V module (" + std::to_string(bytes) +
                " bytes, not a whole number of 32-bit words after a header of 5)");
  }
  std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(words.data()), bytes)) throw Error(path.string() + ": cannot be read");
  if (words[0] != kMagic) throw Error(path.string() + ": not a SPIR-V module (no magic number)");
  return words;
}

ModuleFacts inspect_module(const std::vector<uint32_t>& words, const std::string& name) {
  const auto fail = [&name](const std::string& why) { return Error("shader " + quote(name) + ": " + why); };
  if (words.size() < 5 || words[0] != kMagic) throw fail("not a SPIR-V module (no header with the magic number)");
  std::map<uint32_t, uint32_t> spec_id, binding, set;  // decorations by target id
  std::optional<uint32_t> builtin_workgroup;
  std::map<uint32_t, std::pair<int, uint32_t>> types;           // id -> (0 int, 1 uint, 2 float, 3 bool; width)
  std::map<uint32_t, std::pair<uint32_t, uint32_t>> constants;  // id -> (type id, first literal word)
  std::map<uint32_t, bool> spec_constants;                      // ids of OpSpecConstant*
  std::map<uint32_t, std::vector<uint32_t>> composites;         // id -> constituents
  std::vector<uint32_t> local_size, local_size_id, functions;   // functions: the ids of OpFunction
  size_t function_ends = 0;
  uint32_t last_opcode = 0;
  int compute_entries = 0;
  bool main_entry = false;
  std::optional<uint32_t> entry_function;
  for (size_t at = 5; at < words.size();) {
    const uint32_t count = words[at] >> 16, opcode = words[at] & 0xffff;
    if (count == 0) throw fail("the instruction at word " + std::to_string(at) + " has a word count of 0");
    if (at + count > words.size()) {
      throw fail("the instruction at word " + std::to_string(at) + " (opcode " + std::to_string(opcode) + ", " +
                 std::to_string(count) + " words) runs past the module's end at word " + std::to_string(words.size()));
    }
    const uint32_t* operand = &words[at + 1];
    const uint32_t operands = count - 1;
    // Every operand read below is within the instruction.
    const auto need = [&](uint32_t minimum) {
      if (operands < minimum) {
        throw fail("the instruction at word " + std::to_string(at) + " (opcode " + std::to_string(opcode) + ") has " +
                   std::to_string(operands) + " operands, fewer than " + std::to_string(minimum));
      }
    };
    switch (opcode) {
      case kOpEntryPoint: {
        need(3);
        const char* text = reinterpret_cast<const char*>(&operand[2]);
        const size_t bytes = size_t{operands - 2} * sizeof(uint32_t);
        const void* end = std::memchr(text, '\0', bytes);
        if (end == nullptr) throw fail("an entry point's name without its terminating zero");
        if (operand[0] == kGLCompute) {
          ++compute_entries;
          main_entry = static_cast<const char*>(end) - text == 4 && std::memcmp(text, "main", 4) == 0;
          entry_function = operand[1];
        }
        break;
      }
      case kOpExecutionMode:
        need(2);
        if (operand[1] == kLocalSize) {
          need(5);
          local_size.assign(operand + 2, operand + 5);
        }
        break;
      case kOpExecutionModeId:
        need(2);
        if (operand[1] == kLocalSizeId) {
          need(5);
          local_size_id.assign(operand + 2, operand + 5);
        }
        break;
      case kOpTypeBool:
        need(1);
        types[operand[0]] = {3, 32};
        break;
      case kOpTypeInt:
        need(3);
        types[operand[0]] = {operand[2] != 0 ? 0 : 1, operand[1]};
        break;
      case kOpTypeFloat:
        need(2);
        types[operand[0]] = {2, operand[1]};
        break;
      case kOpConstant:
      case kOpSpecConstant:
        need(3);
        constants[operand[1]] = {operand[0], operand[2]};
        if (opcode == kOpSpecConstant) spec_constants[operand[1]] = true;
        break;
      case kOpSpecConstantTrue:
      case kOpSpecConstantFalse:
        need(2);
        constants[operand[1]] = {operand[0], opcode == kOpSpecConstantTrue ? 1u : 0u};
        spec_constants[operand[1]] = true;
        break;
      case kOpConstantComposite:
      case kOpSpecConstantComposite:
        need(2);
        composites[operand[1]].assign(operand + 2, operand + operands);
        break;
      case kOpDecorate:
        need(2);
        if (operand[1] == kSpecId || operand[1] == kBuiltIn || operand[1] == kBinding || operand[1] == kDescriptorSet) {
          need(3);
        }
        if (operand[1] == kSpecId) spec_id[operand[0]] = operand[2];
        if (operand[1] == kBuiltIn && operand[2] == kWorkgroupSize) builtin_workgroup = operand[0];
        if (operand[1] == kBinding) binding[operand[0]] = operand[2];
        if (operand[1] == kDescriptorSet) set[operand[0]] = operand[2];
        break;
      case kOpFunction:
        need(4);
        functions.push_back(operand[1]);
        break;
      case kOpFunctionEnd:
        ++function_ends;
        break;
      default:
        break;
    }
    last_opcode = opcode;
    at += count;
  }
  // A module cut short at an instruction boundary passes the reading above: its functions must be whole.
  if (last_opcode != kOpFunctionEnd) throw fail("its last instruction is not OpFunctionEnd: the module is cut short");
  if (functions.size() != function_ends) {
    throw fail(std::to_string(functions.size()) + " OpFunction and " + std::to_string(function_ends) +
               " OpFunctionEnd: a function is not whole");
  }
  if (compute_entries != 1 || !main_entry) throw fail("not one compute entry point \"main\"");
  if (std::find(functions.begin(), functions.end(), *entry_function) == functions.end()) {
    throw fail("the entry point's function is not in the module");
  }

  ModuleFacts facts;
  for (const auto& [id, constant_id] : spec_id) {
    const auto constant = constants.find(id);
    if (constant == constants.end() || !spec_constants.count(id)) continue;
    const auto type = types.find(constant->second.first);
    if (type == types.end()) throw fail("specialization constant " + std::to_string(constant_id) + " of unknown type");
    if (type->second.second != 32) {
      throw fail("specialization constant " + std::to_string(constant_id) + " is a " +
                 std::to_string(type->second.second) + "-bit " + type_name(type->second.first) +
                 "; bk_vk sets 32-bit int, uint and float constants and bool ones");
    }
    facts.constants[constant_id] = {type->second.first, constant->second.second};
  }
  // The workgroup size: the WorkgroupSize built-in, else LocalSizeId, else LocalSize.
  const auto component = [&](uint32_t id) -> std::pair<bool, uint32_t> {
    if (spec_id.count(id) && spec_constants.count(id)) return {true, spec_id[id]};
    const auto constant = constants.find(id);
    if (constant == constants.end()) throw fail("a workgroup size component that is not a constant");
    return {false, constant->second.second};
  };
  if (builtin_workgroup) {
    const auto parts = composites.find(*builtin_workgroup);
    if (parts == composites.end() || parts->second.size() != 3) throw fail("a WorkgroupSize that is not 3 components");
    for (size_t i = 0; i < 3; ++i) facts.workgroup[i] = component(parts->second[i]);
  } else if (local_size_id.size() == 3) {
    for (size_t i = 0; i < 3; ++i) facts.workgroup[i] = component(local_size_id[i]);
  } else if (local_size.size() == 3) {
    for (size_t i = 0; i < 3; ++i) facts.workgroup[i] = {false, local_size[i]};
  } else {
    throw fail("no workgroup size");
  }
  for (const auto& [id, number] : binding) facts.bindings.emplace_back(set.count(id) ? set[id] : 0, number);
  return facts;
}

SpecOverrides::SpecOverrides(const std::vector<std::string>& given) {
  for (const std::string& item : given) {
    const size_t equals = item.find('=');
    const std::string id_text = item.substr(0, equals);
    uint64_t id = 0;
    const auto [last, error] = std::from_chars(id_text.data(), id_text.data() + id_text.size(), id);
    if (equals == std::string::npos || id_text.empty() || error != std::errc() ||
        last != id_text.data() + id_text.size() || id > std::numeric_limits<uint32_t>::max() ||
        equals + 1 == item.size()) {
      throw Error("--spec " + quote(item) + ": not <id>=<value> with id a specialization constant's id (0 to " +
                  "4294967295) and a value");
    }
    if (!values_.emplace(static_cast<uint32_t>(id), item.substr(equals + 1)).second) {
      throw Error("--spec " + std::to_string(id) + " is given more than once");
    }
    used_[static_cast<uint32_t>(id)] = false;
  }
}

const std::string* SpecOverrides::take(uint32_t id) {
  const auto value = values_.find(id);
  if (value == values_.end()) return nullptr;
  used_[id] = true;
  return &value->second;
}

void SpecOverrides::check_used(const std::vector<ShaderSpec>& shaders) const {
  std::string unused;
  for (const auto& [id, used] : used_) {
    if (!used) unused += (unused.empty() ? "" : ", ") + std::to_string(id) + "=" + values_.at(id);
  }
  if (unused.empty()) return;
  std::string declared;
  for (const ShaderSpec& shader : shaders) {
    std::string ids;
    for (const auto& [id, value] : shader.values) ids += (ids.empty() ? "" : " ") + std::to_string(id);
    declared += (declared.empty() ? "" : "; ") + shader.shader + " declares " + (ids.empty() ? "none" : ids);
  }
  throw Error("--spec " + unused + ": no shader of this run declares that specialization constant (" +
              (declared.empty() ? std::string("the run created no pipeline") : declared) + ")");
}

ShaderDirectory::ShaderDirectory(std::filesystem::path directory) { directories().push_back(std::move(directory)); }

Pipeline::Pipeline(const Context& context, std::string_view shader, const PipelineInfo& info, SpecOverrides& overrides)
    : shader_(shader), info_(info) {
  const auto fail = [this](const std::string& why) { return Error("pipeline " + quote(shader_) + ": " + why); };
  // The module, checked before the driver sees it (inspect_module).
  const std::vector<uint32_t> words = read_module_file(module_path(shader_));
  const ModuleFacts reflection = inspect_module(words, shader_);
  const auto& limits = context.limits();

  // The values: the module's defaults, then the host file's, then --spec's.
  for (const auto& [id, constant] : reflection.constants) {
    constants_[id] = {static_cast<Constant::Type>(constant.type), constant.bits};
  }
  for (const auto& [id, value] : info.spec) {
    const auto constant = reflection.constants.find(id);
    if (constant == reflection.constants.end()) {
      throw fail(".spec sets id " + std::to_string(id) + ", which the shader does not declare");
    }
    const std::optional<uint32_t> bits = host_bits(value, constant->second.type);
    if (!bits) {
      throw fail(".spec: the value of id " + std::to_string(id) + " is not a " + type_name(constant->second.type) +
                 ", the type the shader declares");
    }
    constants_[id].bits = *bits;
  }
  for (const auto& [id, constant] : reflection.constants) {
    if (const std::string* text = overrides.take(id)) {
      const std::optional<uint32_t> bits = parse_bits(*text, constant.type);
      if (!bits) {
        throw fail("--spec " + std::to_string(id) + "=" + *text + ": not a " + type_name(constant.type) +
                   " (the shader's type of the specialization constant " + std::to_string(id) + ")");
      }
      constants_[id].bits = *bits;
    }
  }
  applied_.shader = shader_;
  for (const auto& [id, constant] : constants_) {
    applied_.values.emplace_back(id, json_value(constant.bits, static_cast<int>(constant.type)));
  }

  // The limits: workgroup size, subgroup size, bindings, push constants.
  for (size_t i = 0; i < 3; ++i) {
    const auto& [is_spec, value] = reflection.workgroup[i];
    workgroup_[i] = is_spec ? constants_.at(value).bits : value;
  }
  const uint64_t invocations = uint64_t{workgroup_[0]} * workgroup_[1] * workgroup_[2];
  if (workgroup_[0] == 0 || workgroup_[1] == 0 || workgroup_[2] == 0 ||
      workgroup_[0] > limits.maxComputeWorkGroupSize[0] || workgroup_[1] > limits.maxComputeWorkGroupSize[1] ||
      workgroup_[2] > limits.maxComputeWorkGroupSize[2] || invocations > limits.maxComputeWorkGroupInvocations) {
    throw fail("workgroup size " + std::to_string(workgroup_[0]) + " x " + std::to_string(workgroup_[1]) + " x " +
               std::to_string(workgroup_[2]) + " is not one the device allows (each at least 1 and at most " +
               std::to_string(limits.maxComputeWorkGroupSize[0]) + " x " +
               std::to_string(limits.maxComputeWorkGroupSize[1]) + " x " +
               std::to_string(limits.maxComputeWorkGroupSize[2]) + ", " +
               std::to_string(limits.maxComputeWorkGroupInvocations) + " invocations in all)");
  }
  if (info.subgroup_size != 0 &&
      (!std::has_single_bit(info.subgroup_size) || info.subgroup_size < context.subgroup_size_min() ||
       info.subgroup_size > context.subgroup_size_max())) {
    throw fail(".subgroup_size " + std::to_string(info.subgroup_size) + " is not a power of 2 from " +
               std::to_string(context.subgroup_size_min()) + " to " + std::to_string(context.subgroup_size_max()));
  }
  for (const auto& [set, binding] : reflection.bindings) {
    if (set != 0 || binding >= info.bindings) {
      throw fail("the shader declares binding " + std::to_string(binding) + " of set " + std::to_string(set) +
                 "; the pipeline has bindings 0 to " + std::to_string(info.bindings) + " - 1 of set 0 (.bindings)");
    }
  }
  if (info.bindings > limits.maxPerStageDescriptorStorageBuffers) {
    throw fail(".bindings " + std::to_string(info.bindings) + " is more than the device's " +
               std::to_string(limits.maxPerStageDescriptorStorageBuffers) + " storage buffers per stage");
  }
  if (info.push_bytes % 4 != 0 || info.push_bytes > limits.maxPushConstantsSize) {
    throw fail(".push_bytes " + std::to_string(info.push_bytes) + " is not a multiple of 4 up to " +
               std::to_string(limits.maxPushConstantsSize));
  }

  // The objects: module, set layout, pipeline layout, pipeline.
  ::vk::ShaderModuleCreateInfo module_info{};
  module_info.codeSize = words.size() * sizeof(uint32_t);
  module_info.pCode = words.data();
  module_ = ::vk::raii::ShaderModule(context.device(), module_info);

  std::vector<::vk::DescriptorSetLayoutBinding> bindings(info.bindings);
  for (uint32_t i = 0; i < info.bindings; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = ::vk::DescriptorType::eStorageBuffer;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = ::vk::ShaderStageFlagBits::eCompute;
  }
  ::vk::DescriptorSetLayoutCreateInfo set_info{};
  set_info.bindingCount = info.bindings;
  set_info.pBindings = bindings.data();
  set_layout_ = ::vk::raii::DescriptorSetLayout(context.device(), set_info);

  ::vk::PushConstantRange push{};
  push.stageFlags = ::vk::ShaderStageFlagBits::eCompute;
  push.size = info.push_bytes;
  const ::vk::DescriptorSetLayout set_layout = *set_layout_;
  ::vk::PipelineLayoutCreateInfo layout_info{};
  layout_info.setLayoutCount = 1;
  layout_info.pSetLayouts = &set_layout;
  layout_info.pushConstantRangeCount = info.push_bytes > 0 ? 1 : 0;
  layout_info.pPushConstantRanges = &push;
  layout_ = ::vk::raii::PipelineLayout(context.device(), layout_info);

  std::vector<::vk::SpecializationMapEntry> entries;
  std::vector<uint32_t> data;
  for (const auto& [id, constant] : constants_) {
    entries.emplace_back(id, static_cast<uint32_t>(data.size() * sizeof(uint32_t)), sizeof(uint32_t));
    data.push_back(constant.bits);
  }
  ::vk::SpecializationInfo specialization{};
  specialization.mapEntryCount = static_cast<uint32_t>(entries.size());
  specialization.pMapEntries = entries.data();
  specialization.dataSize = data.size() * sizeof(uint32_t);
  specialization.pData = data.data();
  ::vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{};
  subgroup.requiredSubgroupSize = info.subgroup_size;
  ::vk::ComputePipelineCreateInfo pipeline_info{};
  pipeline_info.stage.stage = ::vk::ShaderStageFlagBits::eCompute;
  pipeline_info.stage.module = *module_;
  pipeline_info.stage.pName = "main";
  pipeline_info.stage.pSpecializationInfo = &specialization;
  if (info.subgroup_size != 0) pipeline_info.stage.pNext = &subgroup;
  if (info.full_subgroups) pipeline_info.stage.flags = ::vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
  pipeline_info.layout = *layout_;
  pipeline_ = ::vk::raii::Pipeline(context.device(), nullptr, pipeline_info);
}

uint32_t Pipeline::spec_u32(uint32_t id) const {
  const auto constant = constants_.find(id);
  if (constant == constants_.end()) {
    throw Error("pipeline " + quote(shader_) + ": spec_u32(" + std::to_string(id) +
                "): the shader declares no specialization constant " + std::to_string(id));
  }
  if (constant->second.type == Constant::Type::Uint ||
      (constant->second.type == Constant::Type::Int && static_cast<int32_t>(constant->second.bits) >= 0)) {
    return constant->second.bits;
  }
  throw Error("pipeline " + quote(shader_) + ": spec_u32(" + std::to_string(id) + "): the constant is a " +
              type_name(static_cast<int>(constant->second.type)) + ", not a uint");
}

DescriptorSet::DescriptorSet(const Context& context, const Pipeline& pipeline, const std::vector<BufferRange>& ranges)
    : pipeline_(pipeline) {
  const uint32_t bindings = pipeline.info().bindings;
  if (ranges.size() != bindings) {
    throw Error("a descriptor set of pipeline " + quote(pipeline.shader()) + " with " + std::to_string(ranges.size()) +
                " buffers; the pipeline has " + std::to_string(bindings) + " bindings (.bindings)");
  }
  for (const BufferRange& range : ranges) {
    if (range.bytes > context.limits().maxStorageBufferRange) {
      throw Error("a buffer of " + std::to_string(range.bytes) + " bytes is more than a storage buffer descriptor " +
                  "can bind on this device (maxStorageBufferRange " +
                  std::to_string(context.limits().maxStorageBufferRange) + ")");
    }
  }
  ::vk::DescriptorPoolSize size{};
  size.type = ::vk::DescriptorType::eStorageBuffer;
  size.descriptorCount = std::max(bindings, 1u);
  ::vk::DescriptorPoolCreateInfo pool_info{};
  pool_info.flags = ::vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet;
  pool_info.maxSets = 1;
  pool_info.poolSizeCount = 1;
  pool_info.pPoolSizes = &size;
  pool_ = ::vk::raii::DescriptorPool(context.device(), pool_info);

  const ::vk::DescriptorSetLayout layout = pipeline.set_layout();
  ::vk::DescriptorSetAllocateInfo allocation{};
  allocation.descriptorPool = *pool_;
  allocation.descriptorSetCount = 1;
  allocation.pSetLayouts = &layout;
  ::vk::raii::DescriptorSets sets(context.device(), allocation);
  set_ = std::move(sets.front());

  std::vector<::vk::DescriptorBufferInfo> infos(bindings);
  std::vector<::vk::WriteDescriptorSet> writes(bindings);
  for (uint32_t i = 0; i < bindings; ++i) {
    infos[i].buffer = ranges[i].buffer;
    infos[i].offset = ranges[i].offset;
    infos[i].range = ranges[i].bytes;
    writes[i].dstSet = *set_;
    writes[i].dstBinding = i;
    writes[i].descriptorType = ::vk::DescriptorType::eStorageBuffer;
    writes[i].descriptorCount = 1;
    writes[i].pBufferInfo = &infos[i];
  }
  context.device().updateDescriptorSets(writes, {});
}

}  // namespace bk::vk
