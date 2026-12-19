// What a per-op CUDA host file (host/<op>_<variant>.cu) includes: the context its host functions are given, the
// entry a kernel variant registers and the macro that registers it. The host file says how to launch the op (grid,
// block, shared memory, kernel order); the runner does everything else (buffers and their guard regions, transfers,
// restoring and poisoning between iterations, the timer, the launch error check, the checks after every launch).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "bk/div_up.h"
#include "bk/registry.h"
#include "bk/status.h"
#include "bk/tensor.h"

namespace bk::cuda {

// A tensor of the case in device memory: its manifest name, element type and shape, and its buffer. The buffer has
// guard regions before and after it (bk/guard.h): the 4096 elements on each side hold a NaN marker, so that a read
// there reads NaN and a write there ends the run with exit 1 when the runner checks the guards after the launch.
// Only those 4096 elements on each side are covered. An access farther out of range lands in another allocation,
// where it goes unnoticed (a write there may change another buffer, and with it a result, or nothing that is
// checked), or in none, and then the device reports an illegal address: the run exits 1 with the error, and the
// process ends (the card stays usable).
class Tensor {
 public:
  Tensor(std::string name, Dtype dtype, Shape shape, void* data)
      : name_(std::move(name)), dtype_(dtype), shape_(std::move(shape)), data_(data) {}

  const std::string& name() const { return name_; }
  Dtype dtype() const { return dtype_; }
  const Shape& shape() const { return shape_; }
  int64_t numel() const { return element_count(shape_); }
  size_t bytes() const { return static_cast<size_t>(numel()) * kElementBytes; }

  // The buffer as float32 or int32 elements; asking for the other element type is an error (exit 1). Through a
  // const Tensor (an input) the elements are read-only.
  const float* f32() const;
  float* f32();
  const int32_t* i32() const;
  int32_t* i32();

 private:
  std::string name_;
  Dtype dtype_;
  Shape shape_;
  void* data_;  // the first element; a tensor without elements has an address too, between its guards
};

// What prepare and launch are given. A name that the case does not have, a param that is missing or of another
// type, and alloc outside prepare are errors: the runner exits 1 with the reason.
class OpCtx {
 public:
  // An input by its manifest name, read-only. An in-place tensor (a name in the manifest's inputs and expected,
  // CONTEXT §6) is an input and an output: in() and out() give the same buffer. Read-only is the type's promise; a
  // kernel can still store through the address. The runner finds such a store at the end of the run: after the last
  // launch it compares every input that is not in place byte for byte with the values it uploaded, and a difference
  // ends the run with exit 1 (common/include/bk/driver.h). Inputs are not restored between launches, so every later
  // launch reads the changed values, and a store whose bytes a later store puts back is not detected.
  virtual const Tensor& in(std::string_view name) const = 0;

  // An output by its manifest name, float32. At the start of every iteration an in-place output holds its input's
  // values and every other output holds 0xFF bytes (a float32 NaN): the op writes all of its outputs, and any
  // initialisation they need (zero-filling before an accumulation) is part of the op, inside the timer (launch,
  // below). After every launch the runner downloads every output, outside the timer: a variant registered
  // .deterministic = true must give the same bits in every launch as in the first (exit 1 otherwise; a run of one
  // launch, --warmup 0 --iters 1, has nothing to compare); for one registered false the runner writes, next to the
  // last launch's output, its minimum and maximum over all launches, which the tests judge as well.
  virtual Tensor& out(std::string_view name) = 0;

  // A param of the manifest as float32 (an integer or a real number within its range) or as int64 (an integer).
  virtual float param_f32(std::string_view name) const = 0;
  virtual int64_t param_i64(std::string_view name) const = 0;

  // A scratch device buffer of `bytes` bytes under name, zero-filled when created and then left as the op leaves
  // it (no restore, no poison), with guard regions as a Tensor's. Created in prepare only, so that no allocation is
  // timed; launch gets the same buffer by the same name and size.
  virtual void* alloc(std::string_view name, size_t bytes) = 0;

  // The stream to launch on: the default stream, 0, on which the runner records its timer events, so that a launch
  // that leaves the stream out is in the same order and timed as well.
  cudaStream_t stream() const { return 0; }

 protected:
  ~OpCtx() = default;
};

// The host functions of one kernel variant. launch runs the op body in every iteration, inside the device timer,
// and is required; prepare, when given, runs once before the iterations, outside it. NotImplemented from either
// ends the run like a stub (exit 2). Under --selftest skip-op, a check of the harness that leaves the op body out,
// prepare still runs but launch is never called: a launch that is not implemented does not show there (exit 0).
//
// What a launch may contain. The runner records one event on c.stream() just before launch is called and one just
// after it returns, then waits for the second: the device time is everything the device does on that stream
// between the two, so every operation a launch enqueues on c.stream() is timed, in the order enqueued, and the
// device time is their sum (with the gaps between them). A launch may therefore hold any number of them:
// - several kernels, e.g. a two-pass reduction whose second kernel reads a scratch buffer (alloc, in prepare) that
//   the first wrote; stream order makes the first finish before the second starts;
// - cudaMemsetAsync(p, 0, bytes, c.stream()) before a kernel that accumulates into an output, which starts every
//   iteration as NaN; a device-to-device cudaMemcpyAsync(..., c.stream()). cudaMemset without a stream argument
//   goes to the legacy default stream, which c.stream() (0) is, so it is ordered and timed the same; the Async form
//   with c.stream() says so explicitly and stays right if the stream ever changes.
// Not in a launch:
// - allocation (cudaMalloc, cudaFree, which also waits for the device): alloc in prepare;
// - transfers between host and device (cudaMemcpy to or from host memory): the timer leaves transfers out
//   (CONTEXT §7), and the runner does them;
// - waiting or host work between device operations (cudaDeviceSynchronize, cudaStreamSynchronize, a blocking
//   copy, computing on the host): the device idles while the host waits, and the idle time between the events is
//   timed too;
// - work on another stream: whether the events enclose it depends on how the stream was made; use c.stream();
// - cudaGetLastError: the runner checks the launch after it returns, and a call in launch would clear the error.
//
// What timing.json records of the card. "measure" says whether measurement mode was on (--measure; off by default, and
// off in every correctness run of the tests); "power_state" holds NVML's readings before the first timed launch and
// after each; "comparable" is true when every one of them was taken late enough to show the state since the run began
// (a second after the runner began reading) and had at least 0.97 of the card's maximum memory clock. Without --measure
// bk_cuda does nothing more than the launches asked for, so a run whose warm-up ends within that second is not
// comparable ("reason": the state at the timed launches was not observed), though a CUDA process sits at the reference
// state from its start. With --measure, after the requested warm-up launches, it keeps launching the op (a time-based
// warm-up: the same reset, launch and checks as a requested warm-up launch, outside the timers, numbered on after them
// in the checks' messages) until a reading counts and shows the reference memory clock, or 6 s pass; power_state's
// extra_warmup_launches says how many it added (common/include/bk/driver.h). A launch therefore runs more often than
// --warmup + --iters in that mode. In measurement mode the run also records the processes on the card before its first
// timed launch and after its last (processes_before, processes_after: each process's name, type and memory, the
// runner's own left out), so a measured run is not comparable for any of three things: a memory clock below 0.97 of the
// maximum, a timed sample not observed, or a process on the card besides the baseline, Xorg and gnome-shell as graphics
// (processes_reason names it, or says the list could not be read; common/include/bk/power_state.h). Without --measure
// no list is read. The flag certifies the memory clock, not the core clock: a kernel bound by arithmetic rather than by
// memory can still take a different time than its counterpart on another backend while both are comparable
// (common/include/bk/power_state.h). Nor does it rule out a short drop: NVML's readings refresh only about every half
// second, so a drop to a lower state that lasts less than one refresh, between readings or within one, is not seen, and
// such a run can still be recorded comparable.
struct Entry {
  Status (*prepare)(OpCtx&) = nullptr;
  Status (*launch)(OpCtx&) = nullptr;
};

// The registration that BK_REGISTER_CUDA defines.
struct Registration : bk::Registration {
  Registration(std::string_view op, std::string_view variant, Entry entry, VariantInfo info, std::string_view file,
               int line)
      : bk::Registration(op, variant, info, file, line), entry(entry) {}

  std::string_view entry_problem() const override {
    return entry.launch == nullptr ? ".launch is missing (the host function that launches the op)" : "";
  }

  Entry entry;
};

}  // namespace bk::cuda

// Registers a CUDA kernel variant of an op of ops.def, as one statement in the host file:
//
//   BK_REGISTER_CUDA(op00_saxpy, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
//
// The entry and the info are braced lists, passed on as __VA_ARGS__ because of the commas inside them. The op and
// the variant are names of letters, digits and _ (CONTEXT §3); anything else is a compile error with that rule as
// its message. Other problems are reported when the runner starts (exit 1): an op that is not a CUDA op of ops.def,
// a variant name of the runner's own kinds (stub, passthrough, passthrough_bf16, zeros), an (op, variant)
// registered twice, a missing .precision or .deterministic, and a missing .launch.
#define BK_REGISTER_CUDA(op, variant, ...) BK_DEFINE_REGISTRATION(::bk::cuda::Registration, op, variant, __VA_ARGS__)
