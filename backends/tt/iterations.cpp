#include "iterations.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/profiler.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <utility>

#include "bk/error.h"
#include "buffer.h"
#include "device.h"
#include "layout.h"
#include "op.h"
#include "run_files.h"

namespace bk::tt {
namespace {

namespace distributed = ::tt::tt_metal::distributed;
namespace experimental = ::tt::tt_metal::experimental;

constexpr std::string_view kKernelDuration = "DEVICE KERNEL DURATION [ns]";

// How a run puts one tensor on the device: its format, view and padding value. A kernel's from its registration
// (op.h, VariantInfo); the runner's own kinds under --selftest skip-op as their direct runs do (describe).
struct TensorRule {
  DataFormat format;
  View view;
  double padding;
};

TensorRule rule_of(const Registration* registration, Kind kind, const std::string& name, Dtype dtype) {
  if (registration != nullptr) {
    const VariantInfo& info = registration->fields;
    double padding = 0;
    for (const TensorPadding& entry : info.padding) {
      if (entry.tensor == name) padding = entry.value;
    }
    return {tensor_format(info, name, dtype), info.view, padding};
  }
  if (dtype == Dtype::I32) return {DataFormat::Int32, View::LastTwo, 0};
  return {kind == Kind::PassthroughBf16 ? DataFormat::Float16_b : DataFormat::Float32, View::LastTwo, 0};
}

std::string hex(uint32_t bits, size_t bytes) {
  char text[16];
  std::snprintf(text, sizeof text, bytes == 2 ? "0x%04x" : "0x%08x", bits);
  return text;
}

// A tensor of the run on the device: a case's tensor or a scratch buffer.
class RunTensor final : public Tensor {
 public:
  RunTensor(std::string name, Dtype dtype, Shape shape, DeviceBuffer buffer)
      : name_(std::move(name)), dtype_(dtype), shape_(std::move(shape)), buffer_(std::move(buffer)) {}

  const std::string& name() const override { return name_; }
  Dtype dtype() const override { return dtype_; }
  const Shape& shape() const override { return shape_; }
  DataFormat format() const override { return buffer_.layout().format(); }
  View view() const override { return buffer_.layout().view(); }
  Shape padded_shape() const override { return buffer_.layout().padded_shape(); }
  uint32_t num_tiles() const override { return static_cast<uint32_t>(buffer_.layout().num_tiles()); }
  uint32_t tile_bytes() const override { return static_cast<uint32_t>(buffer_.layout().tile_bytes()); }
  uint32_t address() const override { return buffer_.payload_address(); }
  const distributed::MeshBuffer& buffer() const override { return buffer_.mesh_buffer(); }

  DeviceBuffer& device_buffer() { return buffer_; }
  const TensorLayout& layout() const { return buffer_.layout(); }

 private:
  std::string name_;
  Dtype dtype_;
  Shape shape_;
  DeviceBuffer buffer_;
};

// The tensor named name among tensors; an Error naming the ones there otherwise (role "input" or "output").
RunTensor& find_tensor(const std::vector<RunTensor*>& tensors, std::string_view name, const char* role) {
  std::string names;
  for (RunTensor* tensor : tensors) {
    if (tensor->name() == name) return *tensor;
    names += (names.empty() ? "" : ", ") + quote(tensor->name());
  }
  throw Error("the case has no " + std::string(role) + " " + quote(name) + " (its " + role + "s: " + names + ")");
}

// What the run knows before the device is opened: every input's layout and tiles (tilize refuses a value that the
// format cannot hold exactly), every output's layout.
struct Plan {
  std::vector<TensorLayout> input_layouts, output_layouts;
  std::vector<std::vector<std::byte>> input_tiles;
};

Plan plan_of(const Case& case_, const Registration* registration, Kind kind, const std::vector<HostTensor>& inputs) {
  Plan plan;
  for (size_t i = 0; i < case_.inputs().size(); ++i) {
    const InputEntry& entry = case_.inputs()[i];
    const TensorRule rule = rule_of(registration, kind, entry.name, entry.dtype);
    plan.input_layouts.emplace_back(entry.shape, rule.view, rule.format);
    plan.input_tiles.push_back(tilize(inputs[i], plan.input_layouts.back(), rule.padding, entry.name));
  }
  for (const ExpectedEntry& entry : case_.expected()) {
    const TensorRule rule = rule_of(registration, kind, entry.name, Dtype::F32);
    plan.output_layouts.emplace_back(entry.shape, rule.view, rule.format);
  }
  return plan;
}

class TtIterations;

// The OpCtx of one run (op.h).
class Context final : public OpCtx {
 public:
  explicit Context(TtIterations& run) : run_(run) {}

  const Tensor& in(std::string_view name) const override;
  const Tensor& out(std::string_view name) override;
  float param_f32(std::string_view name) const override;
  int64_t param_i64(std::string_view name) const override;
  const Tensor& alloc(std::string_view name, size_t bytes, DataFormat format) override;
  std::string kernel_path(std::string_view relative) const override;
  distributed::MeshDevice& device() override;
  void add_program(::tt::tt_metal::Program program) override;
  MathFidelity math_fidelity() const override;

  bool building = false;  // while the host file's build runs
  std::vector<::tt::tt_metal::Program> programs;

 private:
  TtIterations& run_;
};

class TtIterations final : public Iterations {
 public:
  TtIterations(const Case& case_, const Variant& variant, Plan plan, const RunArgs& args)
      : case_(case_),
        what_(variant.op + " " + variant.variant),
        registration_(variant.registration == nullptr ? nullptr
                                                      : &dynamic_cast<const Registration&>(*variant.registration)),
        plan_(std::move(plan)),
        launches_(int64_t{args.warmup} + args.iters),
        launched_(registration_ != nullptr && args.selftest != Selftest::SkipOp),
        profiled_(launched_),
        files_(args.out_dir),
        context_(*this) {
    size_t index = 0;  // the run's buffers in the order created: their markers
    for (size_t i = 0; i < case_.inputs().size(); ++i) {
      const InputEntry& entry = case_.inputs()[i];
      tensors_.push_back(std::make_unique<RunTensor>(
          entry.name, entry.dtype, entry.shape,
          DeviceBuffer(device_, plan_.input_layouts[i], index++,
                       case_.in_place(entry.name) ? "in-place tensor" : "input", entry.name)));
      tensors_.back()->device_buffer().write(plan_.input_tiles[i]);
      inputs_.push_back(tensors_.back().get());
    }
    for (size_t i = 0; i < case_.expected().size(); ++i) {
      const ExpectedEntry& entry = case_.expected()[i];
      if (case_.in_place(entry.name)) {
        const size_t input = input_index(entry.name);
        outputs_.push_back(inputs_[input]);
        restored_.push_back({inputs_[input], input});
        continue;
      }
      tensors_.push_back(
          std::make_unique<RunTensor>(entry.name, Dtype::F32, entry.shape,
                                      DeviceBuffer(device_, plan_.output_layouts[i], index++, "output", entry.name)));
      outputs_.push_back(tensors_.back().get());
      poisoned_.push_back(tensors_.back().get());
    }
  }

  ~TtIterations() override {
    workloads_.clear();
    context_.programs.clear();
    tensors_.clear();  // every buffer freed before the device is closed (device_'s destructor)
  }

  Status prepare() override {
    if (registration_ == nullptr) return Status::Ok;
    const Status status = named([this] {
      context_.building = true;
      const Status built = registration_->build(context_);
      context_.building = false;
      return built;
    });
    if (status == Status::NotImplemented) return status;
    check_programs();
    if (launched_) named([this] { return compile(); });
    for (::tt::tt_metal::Program& program : context_.programs) {
      // Each program its own runtime id (1, 2, ...): the device profiler tells programs apart by it.
      program.set_runtime_id(workloads_.size() + 1);
      workloads_.push_back(std::make_unique<distributed::MeshWorkload>());
      workloads_.back()->add_program(distributed::MeshCoordinateRange(device_.mesh().shape()), std::move(program));
    }
    context_.programs.clear();
    return Status::Ok;
  }

  void reset() override {
    drain_profiler();
    for (const Restore& restore : restored_) restore.tensor->device_buffer().write(plan_.input_tiles[restore.input]);
    for (RunTensor* output : poisoned_) {
      output->device_buffer().write(std::vector<std::byte>(output->layout().bytes(), std::byte{0xFF}));
    }
  }

  Status body() override {
    if (registration_ == nullptr) throw Error("the iteration path has no op body to run for a variant of this kind");
    return named([this] {
      auto& queue = device_.mesh().mesh_command_queue();
      for (const auto& workload : workloads_) distributed::EnqueueMeshWorkload(queue, *workload, false);
      distributed::Finish(queue);
      pending_profile_ = profiled_;
      return Status::Ok;
    });
  }

  double device_ms() override {
    return named([this] { return profiled_ms(); });
  }

  std::vector<GuardRegions> guards() override {
    std::vector<GuardRegions> regions;
    for (const auto& tensor : tensors_) regions.push_back(tensor->device_buffer().guards());
    return regions;
  }

  void download(size_t index, std::vector<std::byte>& bytes) override {
    RunTensor& output = *outputs_.at(index);
    bytes = untilize(output.device_buffer().read(), output.layout()).data;
  }

  void download_input(size_t index, std::vector<std::byte>& bytes) override {
    RunTensor& input = *inputs_.at(index);
    downloaded_tiles_ = input.device_buffer().read();
    downloaded_input_ = index;
    bytes = untilize(downloaded_tiles_, input.layout()).data;
  }

  // The tiles download_input read last against the tiles uploaded: the elements are equal (the check of the inputs
  // compared them), so a difference is in the padding.
  std::string input_padding_problem(size_t index) override {
    if (downloaded_input_ != index) throw Error("the padding of an input is compared right after its download");
    const std::vector<std::byte>& uploaded = plan_.input_tiles.at(index);
    if (downloaded_tiles_ == uploaded) return {};
    const size_t bytes = inputs_[index]->layout().element_bytes();
    size_t element = 0;
    const auto bits = [bytes](const std::vector<std::byte>& tiles, size_t at) {
      uint32_t value = 0;
      std::memcpy(&value, tiles.data() + at * bytes, bytes);
      return value;
    };
    while (bits(downloaded_tiles_, element) == bits(uploaded, element)) ++element;
    constexpr size_t kTileElements = TensorLayout::kTile * TensorLayout::kTile;
    return "differs from its uploaded tiles in their padding, which holds no element of the tensor (a kernel may read "
           "it, not write it): first in tile " +
           std::to_string(element / kTileElements) + " at position " + std::to_string(element % kTileElements) +
           " of its " + std::to_string(kTileElements) + ", " + hex(bits(downloaded_tiles_, element), bytes) + " now, " +
           hex(bits(uploaded, element), bytes) + " uploaded";
  }

  std::optional<DeviceUuid> device_uuid() override { return std::nullopt; }

  void close() override {
    drain_profiler();
    workloads_.clear();
    tensors_.clear();
    device_.close();  // the device profiler writes its files of the run here
    files_.keep();
  }

 private:
  friend class Context;

  struct Restore {
    RunTensor* tensor;  // the in-place tensor
    size_t input;       // its input's index
  };

  template <typename Run>
  auto named(Run run) -> decltype(run()) {
    try {
      return run();
    } catch (const Error& error) {
      throw Error(what_ + ": " + error.what());
    } catch (const std::exception& error) {
      throw Error(what_ + ": " + tt_message(error));
    }
  }

  size_t input_index(std::string_view name) const {
    for (size_t i = 0; i < case_.inputs().size(); ++i) {
      if (case_.inputs()[i].name == name) return i;
    }
    throw Error("no input " + quote(name));
  }

  // After build: every compute kernel at the registered math fidelity; the device profiler's limit.
  void check_programs() const {
    const MathFidelity registered = *registration_->fields.math_fidelity;
    for (size_t p = 0; p < context_.programs.size(); ++p) {
      for (const auto& meta : ::tt::tt_metal::detail::collect_kernel_meta(context_.programs[p], nullptr)) {
        if (!meta.math_fidelity || *meta.math_fidelity == registered) continue;
        const std::string kernel =
            !meta.name.empty() ? std::string(meta.name) : std::filesystem::path(meta.source).filename().string();
        throw Error(what_ + ": program " + std::to_string(p + 1) + "'s compute kernel " + quote(kernel) +
                    " has math fidelity " + fidelity_name(*meta.math_fidelity) + ", but the variant is registered " +
                    fidelity_name(registered) + ": its ComputeConfig takes c.math_fidelity()");
      }
    }
    const long long programs = static_cast<long long>(context_.programs.size()) * launches_;
    if (profiled_ && programs > kMaxProfiledPrograms) {
      throw Error(what_ + ": " + std::to_string(context_.programs.size()) + " programs times " +
                  std::to_string(launches_) + " launches (--warmup + --iters) are " + std::to_string(programs) +
                  " programs for the device profiler, more than the " + std::to_string(kMaxProfiledPrograms) +
                  " a run may have");
    }
  }

  // The kernels of every program compiled before the first launch, outside the timer and the host wall clock (the
  // first enqueue would compile them otherwise). The TT runtime prints whatever a compiler says to std::cerr (the
  // device profiler's builds note every zone they place); that goes to compile.log next to the runtime's other logs
  // (TT_METAL_LOGS_PATH), so that stderr keeps the runner's own lines. A failed compile is an Error with its log.
  int compile() {
    std::ostringstream said;
    std::streambuf* const stderr_buffer = std::cerr.rdbuf(said.rdbuf());
    try {
      for (::tt::tt_metal::Program& program : context_.programs) {
        ::tt::tt_metal::detail::CompileProgram(&device_.mesh(), program);
      }
    } catch (...) {
      std::cerr.rdbuf(stderr_buffer);
      throw;
    }
    std::cerr.rdbuf(stderr_buffer);
    const char* logs = std::getenv("TT_METAL_LOGS_PATH");
    if (!said.str().empty() && logs != nullptr) {
      std::filesystem::create_directories(logs);
      std::ofstream(std::filesystem::path(logs) / "compile.log", std::ios::app) << said.str();
    }
    return 0;
  }

  // The device profiler's records of the last body: one per program, their kernel durations summed.
  double profiled_ms() {
    pending_profile_ = false;
    ::tt::tt_metal::ReadMeshDeviceProfilerResults(device_.mesh());
    const auto latest = experimental::GetLatestProgramsPerfData();
    const auto chip = latest.find(device_.mesh().get_devices().at(0)->id());
    const size_t records = chip == latest.end() ? 0 : chip->second.size();
    if (records != workloads_.size()) {
      throw Error("the device profiler has " + std::to_string(records) + " records of the launch's programs, not " +
                  std::to_string(workloads_.size()));
    }
    if (records == 0) return 0;
    double ns = 0;
    for (const experimental::ProgramAnalysisData& program : chip->second) {
      const auto duration = program.program_analyses_results.find(std::string(kKernelDuration));
      if (duration == program.program_analyses_results.end()) {
        throw Error("the device profiler's record of a program has no " + std::string(kKernelDuration));
      }
      ns += static_cast<double>(duration->second.duration);
    }
    return ns / 1e6;
  }

  // A warm-up launch's records, read and dropped (checked as a timed one's), so that each read holds one launch.
  void drain_profiler() {
    if (pending_profile_) named([this] { return profiled_ms(); });
  }

  const Case& case_;
  std::string what_;                  // "<op> <variant>"
  const Registration* registration_;  // nullptr for a kind without an op body
  Plan plan_;
  int64_t launches_;
  bool launched_;  // a kernel's run without --selftest skip-op: its programs are enqueued
  bool profiled_;
  bool pending_profile_ = false;
  RunFiles files_;  // declared before the device: removed after it is closed, unless kept (close)
  Device device_;   // declared before the buffers: opened first, closed last
  std::vector<std::unique_ptr<RunTensor>> tensors_;  // every buffer, in the order created
  std::vector<RunTensor*> inputs_, outputs_;         // in the order of the case
  std::vector<Restore> restored_;
  std::vector<RunTensor*> poisoned_;
  std::vector<std::unique_ptr<distributed::MeshWorkload>> workloads_;  // one per program, in the order added
  std::vector<std::byte> downloaded_tiles_;
  std::optional<size_t> downloaded_input_;
  Context context_;
};

const Tensor& Context::in(std::string_view name) const { return find_tensor(run_.inputs_, name, "input"); }

const Tensor& Context::out(std::string_view name) { return find_tensor(run_.outputs_, name, "output"); }

float Context::param_f32(std::string_view name) const { return run_.case_.param_f32(name); }

int64_t Context::param_i64(std::string_view name) const { return run_.case_.param_i64(name); }

const Tensor& Context::alloc(std::string_view name, size_t bytes, DataFormat format) {
  for (const auto& tensor : run_.tensors_) {
    if (tensor->name() != name || tensor->device_buffer().role() != "scratch buffer") continue;
    const size_t created = static_cast<size_t>(tensor->numel()) * tensor->layout().element_bytes();
    if (created != bytes || tensor->format() != format) {
      throw Error("alloc " + quote(name) + " of " + std::to_string(bytes) + " bytes of " + format_name(format) +
                  ", created with " + std::to_string(created) + " bytes of " + format_name(tensor->format()));
    }
    return *tensor;
  }
  if (!building) throw Error("alloc " + quote(name) + " outside build: scratch buffers are created in build");
  const TensorLayout probe({1}, View::LastTwo, format);
  if (bytes % probe.element_bytes() != 0) {
    throw Error("alloc " + quote(name) + " of " + std::to_string(bytes) + " bytes, not whole elements of " +
                format_name(format));
  }
  const Shape shape{static_cast<int64_t>(bytes / probe.element_bytes())};
  run_.tensors_.push_back(
      std::make_unique<RunTensor>(std::string(name), format == DataFormat::Int32 ? Dtype::I32 : Dtype::F32, shape,
                                  DeviceBuffer(run_.device_, TensorLayout(shape, View::LastTwo, format),
                                               run_.tensors_.size(), "scratch buffer", std::string(name))));
  return *run_.tensors_.back();
}

std::string Context::kernel_path(std::string_view relative) const {
  const std::filesystem::path path = std::filesystem::path(kKernelDir) / relative;
  std::error_code status;
  if (!std::filesystem::is_regular_file(path, status)) {
    throw Error("kernel_path " + quote(relative) + ": no such kernel source in " + kKernelDir);
  }
  return path.string();
}

distributed::MeshDevice& Context::device() { return run_.device_.mesh(); }

void Context::add_program(::tt::tt_metal::Program program) {
  if (!building) throw Error("add_program outside build");
  programs.push_back(std::move(program));
}

MathFidelity Context::math_fidelity() const { return *run_.registration_->fields.math_fidelity; }

}  // namespace

std::unique_ptr<Iterations> open_tt_iterations(const Case& case_, const Variant& variant,
                                               const std::vector<HostTensor>& inputs, const RunArgs& args) {
  const Registration* registration =
      variant.registration == nullptr ? nullptr : &dynamic_cast<const Registration&>(*variant.registration);
  Plan plan = plan_of(case_, registration, variant.kind, inputs);
  return std::make_unique<TtIterations>(case_, variant, std::move(plan), args);
}

}  // namespace bk::tt
