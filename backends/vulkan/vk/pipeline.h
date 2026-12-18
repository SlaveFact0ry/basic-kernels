// Compute pipelines of bk_vk: the SPIR-V module of a shader, read from the shader directories; its specialization
// constants as the module declares them (id, type, default value), set by the host file and by --spec; the
// workgroup size they give; the pipeline layout (storage buffers of set 0, push constants); and the descriptor sets
// that bind a pipeline's buffers.
//
// Derived from Cross-Platform-AI (https://github.com/Pseudo-Lab/Cross-Platform-AI), commit
// 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051, MIT License (THIRD_PARTY_NOTICES.md): createDescriptorSetLayout,
// createDescriptorPool, createDescriptorSets, createShaderModule, createPipelineLayout and createComputePipeline of
// examples/13-multiple-dispatches/main.cpp, and, from the code blocks of examples/13-multiple-dispatches/README.md,
// several descriptor sets of one pipeline's layout, each written once when created and bound in turn. Modifications:
// a pipeline per shader and settings instead of one fixed pipeline; the number of bindings, the push constants'
// size, the specialization constants (new: SpecializationInfo from the module's SpecId declarations, the host file's
// values and --spec) and a required subgroup size are the caller's; the workgroup size, the bindings and the limits
// are checked before the pipeline is created; a descriptor set binds buffer ranges, one pool per set.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "bk/timer.h"
#include "vk/buffer.h"
#include "vk/vulkan.h"

namespace bk::vk {

class Context;

// The value of a specialization constant: of the module's 32-bit int, uint or float type, or bool.
using SpecValue = std::variant<int32_t, uint32_t, float, bool>;

// What a host file asks of a pipeline (OpCtx::pipeline). Written with designated initializers, e.g.
// {.bindings = 2, .push_bytes = 8, .spec = {{0, 256u}}}.
struct PipelineInfo {
  uint32_t bindings = 0;    // storage buffers, at bindings 0 to bindings - 1 of set 0
  uint32_t push_bytes = 0;  // the push constants' size in bytes, a multiple of 4 (0: none)
  // Specialization constants by id, the host file's settings (--spec overrides them). The type of a value is the
  // module's: an int literal serves for a uint constant and the reverse when it fits; float and bool must match.
  std::vector<std::pair<uint32_t, SpecValue>> spec;
  uint32_t subgroup_size = 0;   // a required subgroup size (a power of 2 within the device's range), 0: the driver's
  bool full_subgroups = false;  // every subgroup full (the workgroup's x a multiple of the subgroup size)
};

// The --spec values of a run (each "<id>=<value>"), applied to every pipeline whose module declares the id, in the
// module's type. An id that no pipeline of the run declares is an error once the pipelines are created.
class SpecOverrides {
 public:
  // Parses the values given; an id that is not a 32-bit unsigned decimal, an empty value or an id given twice is a
  // bk::Error naming the option. The command line refuses those already (common/src/cli.cpp, a usage error for every
  // kind of run), so here they are a second check for values that do not come from it.
  explicit SpecOverrides(const std::vector<std::string>& given);

  bool empty() const { return values_.empty(); }

  // The text given for id, or nullptr; marks the id used.
  const std::string* take(uint32_t id);

  // bk::Error naming every id given that no pipeline declared; shaders: the shaders of the run's pipelines with the
  // ids each declares, for the message.
  void check_used(const std::vector<ShaderSpec>& shaders) const;

 private:
  std::map<uint32_t, std::string> values_;
  std::map<uint32_t, bool> used_;
};

// A directory that pipelines load <shader>.spv from: BK_VK_SHADER_DIR for bk_vk (runner.cpp), and a check runner's
// own. Defined as a static object of the executable; a shader found in two directories is an error.
struct ShaderDirectory {
  explicit ShaderDirectory(std::filesystem::path directory);
};

// What a pipeline reads from a SPIR-V module: its specialization constants (by id: type 0 int, 1 uint, 2 float,
// 3 bool, and the default value's bits), its workgroup size (each component a specialization constant's id, or a
// literal), and the (set, binding) of its resources.
struct ModuleFacts {
  struct Constant {
    int type;
    uint32_t bits;
  };
  std::map<uint32_t, Constant> constants;
  std::array<std::pair<bool, uint32_t>, 3> workgroup{};  // (true, a SpecId) or (false, a literal)
  std::vector<std::pair<uint32_t, uint32_t>> bindings;
};

// The 32-bit words of a SPIR-V file: bk::Error for a file that cannot be read, is shorter than the header, is not a
// whole number of words, or lacks the magic number.
std::vector<uint32_t> read_module_file(const std::filesystem::path& path);

// The facts of a module (words) that a pipeline needs, after the structural checks that keep a malformed module from
// the driver: every instruction's word count is at least 1 and within the module, every operand read is within its
// instruction, the module ends with OpFunctionEnd, every OpFunction has its OpFunctionEnd, and it has one compute
// entry point "main" whose function is in the module. bk::Error "shader '<name>': <why>" otherwise.
//
// What this guarantees, and what it does not: a module cut short or corrupted in its structure is refused before
// vkCreateShaderModule (such a module, cut at an instruction boundary, made the NVIDIA compiler spin without
// returning). A module that passes may still be invalid in ways that only a validator sees, and what a driver does
// with one (an error, a crash or a hang) cannot be ruled out here: the build's own rule (cmake/BkShaders.cmake)
// produces every module from its GLSL with glslc, and `ctest --preset vulkan` runs spirv-val on each.
ModuleFacts inspect_module(const std::vector<uint32_t>& words, const std::string& name);

class Pipeline {
 public:
  // The pipeline of shader (a bare name, letters, digits and _: its module is <shader>.spv in a shader directory)
  // with info and the --spec overrides. Throws bk::Error naming the shader for a module that cannot be read or is
  // not one compute entry point "main", a .spec id the module does not declare or of another type, a binding
  // outside set 0's first info.bindings, a workgroup size or subgroup size the device does not allow, push
  // constants beyond the device's limit.
  Pipeline(const Context& context, std::string_view shader, const PipelineInfo& info, SpecOverrides& overrides);

  const std::string& shader() const { return shader_; }
  const PipelineInfo& info() const { return info_; }
  ::vk::Pipeline get() const { return *pipeline_; }
  ::vk::PipelineLayout layout() const { return *layout_; }
  ::vk::DescriptorSetLayout set_layout() const { return *set_layout_; }

  // The value the pipeline was created with of the uint (or int, not negative) specialization constant id, --spec
  // included: e.g. a workgroup size, to compute the number of workgroups. bk::Error for an id the module does not
  // declare or of another type.
  uint32_t spec_u32(uint32_t id) const;

  // The workgroup size (x, y, z) the pipeline was created with.
  const std::array<uint32_t, 3>& workgroup_size() const { return workgroup_; }

  // Every specialization constant of the module with the value the pipeline was created with, for timing.json.
  const ShaderSpec& applied() const { return applied_; }

 private:
  struct Constant {
    enum class Type { Int, Uint, Float, Bool } type;
    uint32_t bits;  // the value as the specialization data holds it (VkBool32 for a bool)
  };

  std::string shader_;
  PipelineInfo info_;
  std::map<uint32_t, Constant> constants_;  // by id
  std::array<uint32_t, 3> workgroup_{};
  ShaderSpec applied_;
  // Destroyed in reverse order.
  ::vk::raii::ShaderModule module_ = nullptr;
  ::vk::raii::DescriptorSetLayout set_layout_ = nullptr;
  ::vk::raii::PipelineLayout layout_ = nullptr;
  ::vk::raii::Pipeline pipeline_ = nullptr;
};

// A descriptor set of a pipeline's layout: its bindings 0 to n - 1 written once, when created, with buffer ranges.
class DescriptorSet {
 public:
  // ranges: one per binding of the pipeline (info().bindings of them), each within maxStorageBufferRange.
  DescriptorSet(const Context& context, const Pipeline& pipeline, const std::vector<BufferRange>& ranges);

  ::vk::DescriptorSet get() const { return *set_; }
  const Pipeline& pipeline() const { return pipeline_; }

 private:
  const Pipeline& pipeline_;
  ::vk::raii::DescriptorPool pool_ = nullptr;
  ::vk::raii::DescriptorSet set_ = nullptr;
};

}  // namespace bk::vk
