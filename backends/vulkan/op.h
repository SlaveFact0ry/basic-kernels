// What a per-op Vulkan host file (host/<op>_<variant>.cpp) includes: the context its run function is given, the
// command recording it uses (vk/cmd.h), the entry a kernel variant registers and the macro that registers it. The host
// file says how to run the op (pipelines and their settings, descriptor sets, how the dispatches are split, where the
// barriers go, where a submission ends); the runner does everything else (the device, buffers and their guard
// regions, transfers, restoring and poisoning between iterations, the timer, the checks after every launch).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

#include "bk/div_up.h"
#include "bk/registry.h"
#include "bk/status.h"
#include "bk/tensor.h"
#include "vk/buffer.h"
#include "vk/cmd.h"
#include "vk/pipeline.h"
#include "vk/submit.h"

namespace bk::vk {

// A tensor of the case on the device (an input, an output, or a scratch buffer of alloc): its manifest name, element
// type, shape, and its buffer, which has guard regions of 4096 elements before and after it (run_buffers.h).
//
// A descriptor set binds binding(): from the tensor's first element to the end of the guard after it. So:
// - a shader's runtime array over a tensor has length() = numel() + 4096: take the element count from push
//   constants (as op00_saxpy's n), never from length();
// - a load up to 4096 elements past the end reads NaN (the comparison fails the output); a store there ends the run
//   with exit 1 when the runner checks the guards after the launch;
// - an access before the first element, or farther past the end, falls outside the descriptor's range: on this
//   driver (NVIDIA 580.196.11; measured) a store is dropped and a load reads 0, which no check sees; by the Vulkan
//   specification it is undefined.
class Tensor {
 public:
  Tensor(std::string name, Dtype dtype, Shape shape, BufferRange range, BufferRange binding)
      : name_(std::move(name)), dtype_(dtype), shape_(std::move(shape)), range_(range), binding_(binding) {}

  const std::string& name() const { return name_; }
  Dtype dtype() const { return dtype_; }
  const Shape& shape() const { return shape_; }
  int64_t numel() const { return element_count(shape_); }
  size_t bytes() const { return static_cast<size_t>(numel()) * kElementBytes; }

  // The tensor's elements: what a transfer of the host file reads or writes (Cmd::fill, Cmd::copy).
  const BufferRange& range() const { return range_; }

  // What a descriptor set binds (OpCtx::descriptor_set): the elements and the guard after them.
  const BufferRange& binding() const { return binding_; }

 private:
  std::string name_;
  Dtype dtype_;
  Shape shape_;
  BufferRange range_, binding_;
};

// What a host file's run function is given. A name that the case does not have, a param that is missing or of another
// type, a pipeline or descriptor set asked for again with other settings, and alloc of a new name after the priming
// run are errors: the runner exits 1 with the reason.
class OpCtx {
 public:
  // An input by its manifest name. An in-place tensor (a name in the manifest's inputs and expected, CONTEXT §6) is
  // an input and an output: in() and out() give the same buffer. A shader can store into any buffer it binds, an
  // input's included. The runner finds such a store at the end of the run: after the last launch it compares every
  // input that is not in place byte for byte with the values it uploaded, and a difference ends the run with exit 1
  // (common/include/bk/driver.h). Inputs are not restored between launches, so every later launch reads the changed
  // values, and a store whose bytes a later store puts back is not detected.
  virtual const Tensor& in(std::string_view name) const = 0;

  // An output by its manifest name, float32. At the start of every iteration an in-place output holds its input's
  // values and every other output holds 0xFF bytes (a float32 NaN): the op writes all of its outputs, and any
  // initialisation they need (zero-filling before an accumulation: Cmd::fill, then a barrier) is part of the op,
  // inside the timer. After every launch the runner downloads every output, outside the timer: a variant registered
  // .deterministic = true must give the same bits in every launch as in the first (exit 1 otherwise; a run of one
  // launch, --warmup 0 --iters 1, has nothing to compare); for one registered false the runner writes, next to the
  // last launch's output, its minimum and maximum over all launches, which the tests judge as well.
  virtual Tensor& out(std::string_view name) = 0;

  // A param of the manifest as float32 (an integer or a real number within its range) or as int64 (an integer).
  virtual float param_f32(std::string_view name) const = 0;
  virtual int64_t param_i64(std::string_view name) const = 0;

  // A scratch device buffer of `bytes` bytes (a multiple of 4) under name, as a float32 tensor of bytes / 4
  // elements, zero-filled when created and then left as the op leaves it (no restore, no poison), with guard regions
  // as a case's tensor. Created in the priming run only (its first call there), so that no allocation is timed;
  // later runs get the same buffer by the same name and size.
  virtual Tensor& alloc(std::string_view name, size_t bytes) = 0;

  // The pipeline of shaders/<shader>.comp with info (vk/pipeline.h: bindings, push constants, specialization
  // constants as host settings, which --spec overrides), created at the first call, in the priming run; later calls
  // with the same shader give it again (other settings are an error).
  virtual const Pipeline& pipeline(std::string_view shader, const PipelineInfo& info) = 0;

  // The descriptor set `name` of pipeline, binding the tensors in order to bindings 0, 1, ... (their binding()),
  // created and written at the first call; later calls with the same name give it again (another pipeline or other
  // tensors are an error).
  virtual const DescriptorSet& descriptor_set(std::string_view name, const Pipeline& pipeline,
                                              std::initializer_list<std::reference_wrapper<const Tensor>> tensors) = 0;

  // A command buffer to record into, then to submit, then to wait for; as often and in the order the op needs.
  virtual Cmd& begin() = 0;
  virtual Submission submit(Cmd& cmd) = 0;
  virtual void wait(Submission submission) = 0;

 protected:
  ~OpCtx() = default;
};

// The host function of a kernel variant: records, submits and waits for the op body of one iteration.
//
// When it runs. Once before the iterations, outside the timer and not counted as warm-up (the priming run: the first
// calls of pipeline, descriptor_set and alloc create their objects there, so that --warmup 0 times no creation), then
// once per iteration, warm-up and timed. Under --selftest skip-op, a check of the harness that leaves the op body out,
// it is never called. NotImplemented ends the run like a stub (exit 2).
//
// What is timed. Every command buffer begun with c.begin() starts with a timestamp and ends, at c.submit(), with
// another (vk/timer.h); an iteration's device time is the sum of these intervals over its submissions. So every
// command recorded between begin and submit is timed, in the order recorded: several dispatches, fills and copies,
// with the barriers between them (a zero-fill, a barrier, then an accumulating dispatch; two dispatches with a
// barrier between). The time between two submissions (the host waiting, recording, submitting) is not; two
// submissions that run at once on the device are counted both. The host wall-clock time (host_wall_ms) is that of the
// whole call, from just before it to its return, waits included.
//
// What else runs on the card, in measurement mode only (--measure; off by default, and off in every correctness run of
// the tests). Between the launches of a timed run the runner keeps the card busy with work of its own
// (backends/vulkan/busy.h): copies of private buffers (vkCmdCopyBuffer), on a second queue, while the host checks the
// launch; and before the first timed launch a lead-in of the same work, until NVML reports the memory clock of the
// reference state at least a second after the runner began reading it (up to 6 s; common/include/bk/driver.h). Without
// it the card sits at a lower state between bk_vk's short submissions and a memory-bound op runs about 1.9 times slower
// than under CUDA. That work has finished before the runner submits the reset and the op body: none of it is in the
// timed interval or on the device while the op runs, and it touches no buffer of the op. Without --measure the runner
// submits nothing of the kind, and the launch counts are exactly --warmup and --iters.
//
// What timing.json records of the card. "measure" says whether measurement mode was on; "power_state" holds NVML's
// readings before the first timed launch and after each, and what the mode did (the lead-in's outcome and length, the
// stretches of that work; "off", 0, 0 without it); "comparable" is true when every one of those readings was taken late
// enough to show the state since the run began and had at least 0.97 of the card's maximum memory clock, which a run
// without --measure seldom has (its first readings come within a second of the runner's start). In measurement mode the
// run also records the processes on the card before its first timed launch and after its last (processes_before,
// processes_after: each process's name, type and memory, the runner's own left out), so a measured run is not
// comparable for any of three things: a memory clock below 0.97 of the maximum, a timed sample not observed, or a
// process on the card besides the baseline, Xorg and gnome-shell as graphics (processes_reason names it, or says the
// list could not be read; common/include/bk/power_state.h). Without --measure no list is read. It certifies the memory
// clock at the timed launches, not the core clock: under the work above the SM clock varies with what ran on the card
// before: 1215-1365 MHz in runs started on a card idle for 20 s, up to 1860 MHz in runs started just after a CUDA
// process had used it, against 1695 MHz in a CUDA process (driver 580.196.11), so a kernel bound by arithmetic rather
// than by memory can still take a different time than its CUDA counterpart while both are comparable; the core clocks
// are recorded beside the memory clocks (common/include/bk/power_state.h). Nor does it rule out a short drop: NVML's
// readings refresh only about every half second, so a drop to a lower state that lasts less than one refresh, between
// readings or within one, is not seen, and such a run can still be recorded comparable.
//
// The rules. Every submission must be waited for before run returns, and every command buffer begun must be
// submitted: exit 1 otherwise (the runner reads the timestamps after run returns). At most 64 command buffers per
// call (the query pool's size): exit 1 for one more. Allocation (alloc, pipeline, descriptor_set) belongs in the
// priming run. Barriers between the op's own commands are the host file's: the runner orders only its restore and
// poison (and its transfers) before the op's first command and after its last.
using Run = Status (*)(OpCtx&);

// The registration that BK_REGISTER_VK defines.
struct Registration : bk::Registration {
  Registration(std::string_view op, std::string_view variant, Run run, VariantInfo info, std::string_view file,
               int line)
      : bk::Registration(op, variant, info, file, line), run(run) {}

  std::string_view entry_problem() const override {
    return run == nullptr ? "the run function is missing (the host function that records and submits the op)" : "";
  }

  Run run;
};

}  // namespace bk::vk

// Registers a Vulkan kernel variant of an op of ops.def, as one statement in the host file:
//
//   BK_REGISTER_VK(op00_saxpy, naive, run, {.precision = "fp32", .deterministic = true});
//
// run is the host function; the info is a braced list, passed on as __VA_ARGS__ because of the commas inside it.
// The op and the variant are names of letters, digits and _ (CONTEXT §3); anything else is a compile error with that
// rule as its message. Other problems are reported when the runner starts (exit 1): an op that is not a Vulkan op of
// ops.def, a variant name of the runner's own kinds (stub, passthrough, passthrough_bf16, zeros), an (op, variant)
// registered twice, a missing .precision or .deterministic, and a run function that is null.
#define BK_REGISTER_VK(op, variant, ...) BK_DEFINE_REGISTRATION(::bk::vk::Registration, op, variant, __VA_ARGS__)
