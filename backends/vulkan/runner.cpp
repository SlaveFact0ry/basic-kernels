// bk_vk, the Vulkan runner (CONTEXT §7). The shared driver (common/) implements the command line, the registry, the
// case files, the iteration rules and the exit codes; this file is the Vulkan backend, on the wrapper in vk/. The
// per-op host files (host/) are sources of this executable as well, and the shaders (shaders/) are compiled into
// BK_VK_SHADER_DIR (backends/vulkan/CMakeLists.txt).
//
// The iteration path (driver.h, Iterations): the priming run (prepare), then per iteration the restore and the poison
// in a command buffer of the runner's own, outside the timer, ending with a transfer -> compute barrier (reset); the
// host file's run, timed by the timestamps of its submissions (body, vk/timer.h); and the checks after each launch.
// --selftest drop-barrier records the restore and the poison at the start of the host file's first command buffer of
// the iteration instead, without that barrier: a hazard that the validation layer must report.
//
// BK_VK_VALIDATION=1 turns on the Vulkan validation layer with synchronisation validation (vk/context.h): every
// message goes to stderr as one line, and any message ends the command with exit 1, checked once the device of the
// command is closed, so that the messages of its destruction count as well.
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>

#include "bk/driver.h"
#include "bk/error.h"
#include "bk/registry.h"
#include "busy.h"
#include "op.h"
#include "run_buffers.h"
#include "vk/context.h"
#include "vk/pipeline.h"
#include "vk/timer.h"

namespace bk::vk {
namespace {

const ShaderDirectory kShaders{BK_VK_SHADER_DIR};

// The tensor named name in tensors (a vector of Tensor, const or not); an Error naming the ones there otherwise.
// role: "input" or "output", for the message.
template <typename Tensors>
auto& find_tensor(Tensors& tensors, std::string_view name, const char* role) {
  std::string names;
  for (auto& tensor : tensors) {
    if (tensor.name() == name) return tensor;
    names += (names.empty() ? "" : ", ") + quote(tensor.name());
  }
  throw Error("the case has no " + std::string(role) + " " + quote(name) + " (its " + role + "s: " + names + ")");
}

bool same_info(const PipelineInfo& a, const PipelineInfo& b) {
  return a.bindings == b.bindings && a.push_bytes == b.push_bytes && a.spec == b.spec &&
         a.subgroup_size == b.subgroup_size && a.full_subgroups == b.full_subgroups;
}

// The OpCtx of one run: the case's tensors on the device, its params, the scratch buffers, pipelines and descriptor
// sets the host file creates (in the priming run), and its command buffers, each timed (vk/timer.h). Its errors get
// the variant's name from VkIterations, which calls the host function.
class RunContext final : public OpCtx {
 public:
  RunContext(Device& device, const Case& case_, RunBuffers& buffers, Timer& timer, SpecOverrides& overrides)
      : device_(device), case_(case_), buffers_(buffers), timer_(timer), overrides_(overrides) {
    for (const InputEntry& entry : case_.inputs()) {
      const GuardedBuffer& buffer = buffers.input(entry.name);
      inputs_.emplace_back(entry.name, entry.dtype, entry.shape, buffer.payload(), buffer.binding());
    }
    for (const ExpectedEntry& entry : case_.expected()) {
      const GuardedBuffer& buffer = buffers.output(entry.name);
      outputs_.emplace_back(entry.name, Dtype::F32, entry.shape, buffer.payload(), buffer.binding());
    }
  }

  const Tensor& in(std::string_view name) const override { return find_tensor(inputs_, name, "input"); }
  Tensor& out(std::string_view name) override { return find_tensor(outputs_, name, "output"); }
  float param_f32(std::string_view name) const override { return case_.param_f32(name); }
  int64_t param_i64(std::string_view name) const override { return case_.param_i64(name); }

  Tensor& alloc(std::string_view name, size_t bytes) override {
    for (Tensor& scratch : scratch_) {
      if (scratch.name() != name) continue;
      if (scratch.bytes() != bytes) {
        throw Error("alloc " + quote(name) + " of " + std::to_string(bytes) + " bytes, created with " +
                    std::to_string(scratch.bytes()));
      }
      return scratch;
    }
    created_in_priming_run("alloc " + quote(name));
    if (bytes % kElementBytes != 0) {
      throw Error("alloc " + quote(name) + " of " + std::to_string(bytes) + " bytes, not a multiple of 4");
    }
    const GuardedBuffer& buffer = buffers_.add_scratch(name, bytes);
    scratch_.emplace_back(std::string(name), Dtype::F32, Shape{static_cast<int64_t>(bytes / kElementBytes)},
                          buffer.payload(), buffer.binding());
    return scratch_.back();
  }

  const Pipeline& pipeline(std::string_view shader, const PipelineInfo& info) override {
    for (const auto& pipeline : pipelines_) {
      if (pipeline->shader() != shader) continue;
      if (!same_info(pipeline->info(), info)) {
        throw Error("pipeline " + quote(shader) +
                    " asked for again with other settings: one pipeline per shader in a run");
      }
      return *pipeline;
    }
    created_in_priming_run("pipeline " + quote(shader));
    pipelines_.push_back(std::make_unique<Pipeline>(device_.context, shader, info, overrides_));
    return *pipelines_.back();
  }

  const DescriptorSet& descriptor_set(std::string_view name, const Pipeline& pipeline,
                                      std::initializer_list<std::reference_wrapper<const Tensor>> tensors) override {
    std::vector<const Tensor*> bound;
    for (const Tensor& tensor : tensors) bound.push_back(&tensor);
    for (const auto& [set_name, set] : sets_) {
      if (set_name != name) continue;
      if (&set.first->pipeline() != &pipeline || set.second != bound) {
        throw Error("descriptor set " + quote(name) + " asked for again with another pipeline or other tensors");
      }
      return *set.first;
    }
    created_in_priming_run("descriptor set " + quote(name));
    std::vector<BufferRange> ranges;
    for (const Tensor* tensor : bound) ranges.push_back(tensor->binding());
    sets_.emplace_back(std::string(name),
                       std::pair{std::make_unique<DescriptorSet>(device_.context, pipeline, ranges), bound});
    return *sets_.back().second.first;
  }

  Cmd& begin() override {
    Cmd& cmd = device_.submitter.begin();
    timer_.start(cmd);
    if (before_first) {
      before_first(cmd);
      before_first = nullptr;
    }
    return cmd;
  }

  Submission submit(Cmd& cmd) override {
    timer_.stop(cmd);
    return device_.submitter.submit(cmd);
  }

  void wait(Submission submission) override { device_.submitter.wait(submission); }

  // The specialization constants of the pipelines created, in the order they were created.
  std::vector<ShaderSpec> specialization() const {
    std::vector<ShaderSpec> applied;
    for (const auto& pipeline : pipelines_) applied.push_back(pipeline->applied());
    return applied;
  }

  bool priming = false;  // set while the priming run runs
  // --selftest drop-barrier: the restore and the poison, recorded at the start of the next command buffer begun.
  std::function<void(Cmd&)> before_first;

 private:
  void created_in_priming_run(const std::string& what) const {
    if (!priming) {
      throw Error(what + " after the priming run: the first run, outside the timer, creates every scratch buffer, " +
                  "pipeline and descriptor set");
    }
  }

  Device& device_;
  const Case& case_;
  RunBuffers& buffers_;
  Timer& timer_;
  SpecOverrides& overrides_;
  std::vector<Tensor> inputs_;   // in the order of case_.inputs()
  std::vector<Tensor> outputs_;  // in the order of case_.expected()
  std::deque<Tensor> scratch_;   // a deque: a tensor stays where it is
  std::vector<std::unique_ptr<Pipeline>> pipelines_;
  std::vector<std::pair<std::string, std::pair<std::unique_ptr<DescriptorSet>, std::vector<const Tensor*>>>> sets_;
};

// The device and everything on it for one run on the iteration path, freed in reverse order once the device is idle.
struct RunState {
  RunState(ValidationLog& log, const Case& case_, const std::vector<HostTensor>& inputs, SpecOverrides& overrides)
      : device(log),
        buffers(device, case_, inputs),
        timer(device.context),
        context(device, case_, buffers, timer, overrides) {
    for (const ExpectedEntry& entry : case_.expected()) {
      GuardedBuffer& output = buffers.output(entry.name);
      if (!case_.in_place(entry.name)) {
        poisoned.push_back(&output);
        continue;
      }
      // The device copy of an in-place tensor's input, from which reset restores it.
      for (size_t i = 0; i < case_.inputs().size(); ++i) {
        if (case_.inputs()[i].name != entry.name || output.bytes() == 0) continue;
        restored.push_back({&output, Buffer::device_local(device.context, output.bytes())});
        device.transfers.fill(restored.back().input.whole(), 0);  // device buffers are zero-filled when allocated
        device.transfers.upload(inputs[i].data.data(), restored.back().input.whole());
      }
    }
  }

  ~RunState() {
    try {
      device.context.device().waitIdle();  // nothing the device still runs uses a buffer freed below
    } catch (...) {                        // a lost device: nothing runs any more
    }
  }

  // The restore of every in-place tensor and the poison of every other output, recorded into cmd.
  void record_reset(Cmd& cmd) const {
    for (const Restore& restore : restored) cmd.copy(restore.input.whole(), restore.tensor->payload());
    for (const GuardedBuffer* output : poisoned) cmd.fill(output->payload(), 0xFFFFFFFFu);
  }

  struct Restore {
    GuardedBuffer* tensor;  // the in-place tensor's buffer
    Buffer input;           // a copy of its input
  };

  Device device;
  std::optional<Busy> busy;  // the work of measurement mode (busy.h): made at its first stretch, so none without it
  RunBuffers buffers;
  std::vector<Restore> restored;
  std::vector<GuardedBuffer*> poisoned;  // the outputs that are not in place
  Timer timer;
  RunContext context;
};

// The iteration path of bk_vk (bk::Iterations). Every error of the priming run and of the op body (the host
// function's own, its OpCtx's, a Vulkan call's) starts with "<op> <variant>: ".
class VkIterations final : public Iterations {
 public:
  VkIterations(ValidationLog& log, const Case& case_, const Variant& variant, const std::vector<HostTensor>& inputs,
               const RunArgs& args)
      : log_(log),
        case_(case_),
        what_(variant.op + " " + variant.variant),
        run_(variant.kind == Kind::Kernel ? static_cast<const Registration*>(variant.registration)->run : nullptr),
        skip_op_(args.selftest == Selftest::SkipOp),
        drop_barrier_(args.selftest == Selftest::DropBarrier),
        overrides_(args.spec) {
    state_.emplace(log, case_, inputs, overrides_);
  }

  // The priming run: one run of the host file outside the timer, which creates its pipelines, descriptor sets and
  // scratch buffers; left out under --selftest skip-op, which leaves the op body out. Then every --spec id must
  // have been declared by a pipeline of the run.
  Status prepare() override {
    if (run_ != nullptr && !skip_op_) {
      const Status status = named([this] {
        state_->timer.restart();
        state_->context.priming = true;
        const Status status = run_(state_->context);
        state_->context.priming = false;
        if (status == Status::Ok) check_finished("the priming run");
        return status;
      });
      if (status == Status::NotImplemented) return status;
    }
    overrides_.check_used(state_->context.specialization());
    return Status::Ok;
  }

  void reset() override {
    if (drop_barrier_) {
      state_->context.before_first = [this](Cmd& cmd) {
        barrier_before_transfers(cmd);
        state_->record_reset(cmd);  // and no barrier between them and the op's commands that follow
      };
      return;
    }
    state_->device.transfers.commands([this](Cmd& cmd) { state_->record_reset(cmd); });
  }

  Status body() override {
    if (run_ == nullptr) throw Error("the iteration path has no op body to run for a variant of this kind");
    // The work between launches has finished before the timed interval (driver.h, finish_busy): checked here, so
    // that a stretch left running can never share the device with the op body.
    if (state_->busy && state_->busy->running()) {
      throw Error("the work between launches still runs at the op body (busy.h)");
    }
    return named([this] {
      state_->timer.restart();
      const Status status = run_(state_->context);
      if (status == Status::Ok) check_finished("run");
      return status;
    });
  }

  double device_ms() override { return state_->timer.elapsed_ms(); }

  std::vector<GuardRegions> guards() override { return state_->buffers.guards(); }

  void download(size_t index, std::vector<std::byte>& bytes) override {
    state_->buffers.output(case_.expected().at(index).name).download(bytes);
  }

  void download_input(size_t index, std::vector<std::byte>& bytes) override {
    state_->buffers.input(case_.inputs().at(index).name).download(bytes);
  }

  std::optional<DeviceUuid> device_uuid() override { return state_->device.context.device_uuid(); }

  bool start_busy(bool lead_in) override {
    if (!state_->busy) state_->busy.emplace(state_->device.context);
    if (!state_->busy->available()) return false;
    state_->busy->start(lead_in);
    return true;
  }

  void finish_busy() override {
    if (state_->busy) state_->busy->finish();
  }

  int busy_stretches() const override { return state_->busy ? state_->busy->submitted() : 0; }

  void close() override {
    applied_ = state_->context.specialization();
    state_.reset();
    log_.check();
  }

  std::vector<ShaderSpec> specialization() const override { return applied_; }

 private:
  // run(), with an Error it throws prefixed by "<op> <variant>: ".
  template <typename Run>
  Status named(Run run) {
    try {
      return run();
    } catch (const Error& error) {
      throw Error(what_ + ": " + error.what());
    } catch (const ::vk::SystemError& error) {
      throw Error(what_ + ": " + error.what());
    }
  }

  // Every command buffer the host file began is submitted, and every submission waited for: the timestamps are
  // read after it returns, and its buffers are reset and checked next.
  void check_finished(const std::string& where) const {
    const size_t submitted = state_->device.submitter.submitted(), recording = state_->device.submitter.recording();
    if (submitted + recording == 0) return;
    throw Error(where + " returned with " + std::to_string(submitted) + " submission" + (submitted == 1 ? "" : "s") +
                " not waited for and " + std::to_string(recording) + " command buffer" + (recording == 1 ? "" : "s") +
                " begun and not submitted: the host file waits for every submission (c.wait(c.submit(cmd))) before "
                "it returns");
  }

  ValidationLog& log_;
  const Case& case_;
  std::string what_;  // "<op> <variant>", for the messages
  Run run_;           // the kernel's host function; nullptr for a kind without an op body
  bool skip_op_, drop_barrier_;
  SpecOverrides overrides_;
  std::optional<RunState> state_;  // the device of the run, until close
  std::vector<ShaderSpec> applied_;
};

class VkBackend final : public Backend {
 public:
  explicit VkBackend(ValidationLog& log) : log_(log) {}

  void info(std::ostream& out) override {
    std::ostringstream facts;
    {
      const Context context(log_);
      context.info(facts);
      print_power_info(facts, context.device_uuid());
    }  // closed: a message of its destruction is counted before the check
    log_.check();
    out << facts.str();
  }

  std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                     const std::vector<HostTensor>& expected, const RunArgs&) override {
    std::vector<HostTensor> outputs;
    {
      Device device(log_);  // declared first: closed after the buffers are freed
      RunBuffers buffers(device, case_, inputs);
      for (size_t i = 0; i < case_.expected().size(); ++i) {
        GuardedBuffer& output = buffers.output(case_.expected()[i].name);
        if (kind == Kind::Passthrough) {
          output.upload(expected[i].data);  // through a staging buffer: one copy to the device
        } else {
          output.fill_zero();  // an in-place output holds its input until now
        }
      }
      for (const ExpectedEntry& entry : case_.expected()) {
        outputs.push_back(HostTensor{Dtype::F32, entry.shape, {}});
        buffers.output(entry.name).download(outputs.back().data);  // one copy from the device, then to the host
      }
    }
    log_.check();
    return outputs;
  }

  std::unique_ptr<Iterations> open_iterations(const Case& case_, const Variant& variant,
                                              const std::vector<HostTensor>& inputs, const RunArgs& args) override {
    return std::make_unique<VkIterations>(log_, case_, variant, inputs, args);
  }

 private:
  ValidationLog& log_;
};

}  // namespace
}  // namespace bk::vk

int main(int argc, char** argv) {
  bk::vk::ValidationLog log;  // outlives every device of the command
  bk::vk::VkBackend backend(log);
  const int code = bk::run_runner(argc, argv,
                                  {.backend = "vk",
                                   .ops_bit = bk::kVk,
                                   .device_timer = "vk_timestamp",
                                   .spec = true,
                                   .drop_barrier = true,
                                   .measure = true},
                                  backend);
  // Every path that closes a device checks the messages itself, and its error is the run's (printed once). A message
  // that no check saw (a run that ended otherwise, exit 2) still ends the command with exit 1; a run that failed
  // already keeps its error as the last line.
  if (code != 1 && !log.reported()) {
    try {
      log.check();
    } catch (const bk::Error& error) {
      std::cerr << "bk_vk: error: " << error.what() << std::endl;
      return 1;
    }
  }
  return code;
}
