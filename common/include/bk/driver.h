// The driver shared by the runners: a runner's main() names its backend, gives its device side, and hands over its
// command line. The driver implements the command line, the registry checks, the case I/O, the iteration rules
// (counts, --selftest skip-op, the times and their medians), the checks after every launch (guards, determinism,
// envelopes) and after the last one (the inputs) and the outputs; the backend does the device work only.
#pragma once

#include <cstddef>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bk/case.h"
#include "bk/cli.h"
#include "bk/guard.h"
#include "bk/power_state.h"
#include "bk/registry.h"
#include "bk/status.h"
#include "bk/tensor.h"
#include "bk/timer.h"

namespace bk {

// What the driver needs to know about a runner's backend.
struct Runner {
  std::string_view backend;       // "cuda", "vk" or "tt": the runner is bk_<backend> (CONTEXT §7)
  unsigned ops_bit;               // the backend's bit in ops.def: kCuda, kVk or kTt (bk/registry.h)
  std::string_view device_timer;  // timing.json's "timer" of a kernel run: "cudaEvent", ... (CONTEXT §7)
  bool spec = false;              // accepts --spec and writes "spec" in timing.json (bk_vk only)
  bool drop_barrier = false;      // accepts --selftest drop-barrier (bk_vk only)
  bool measure = false;           // accepts --measure, measurement mode (bk_cuda and bk_vk)
  bool describe = false;          // has the describe command (Backend::describe; bk_tt only)
  bool power_state = true;        // records the card's state of a timed run (NVML); false: bk_tt, no NVML card
};

// What `describe` prints of one variant: (key, value) pairs in the order printed. A key is letters, digits, _ and .;
// a value is not empty, neither starts nor ends with a space and holds no line break.
using Description = std::vector<std::pair<std::string, std::string>>;

// The device side of one run on the iteration path: a kernel, or any kind but stub under --selftest skip-op. The
// backend opens it with the device and the buffers of the run (one per input and per output, each zero-filled when
// allocated, an in-place output sharing its input's buffer, CONTEXT §6; the inputs uploaded) and a device copy of
// every in-place tensor's input; destroying it frees them and closes the device, on every path. Every buffer the op
// can reach (the inputs, the outputs, the scratch buffers it creates) has guard regions before and after it
// (bk/guard.h): the backend allocates the room, fills the guards with guard_word(i), i counting the buffers of the
// run from 0 in the order they are created, and hands the op the payload's address. The driver calls prepare once,
// then for every iteration, warm-up and timed, reset and (unless --selftest skip-op leaves the op body out) body,
// device_ms, guards and download of every output (the checks after each launch, outside the timer); a skip-op run
// calls guards and download once, after its last reset. Then, once, download_input of every input that is not in
// place (the check of the inputs). After the last of them the driver calls close, then specialization, before it
// writes any output.
class Iterations {
 public:
  virtual ~Iterations() = default;

  // The one-time setup of the op, outside the timer (CUDA: the host file's prepare; Vulkan: the priming run, one
  // run of the host file, which creates its pipelines and descriptor sets: an op body, so that --selftest skip-op
  // leaves it out). NotImplemented ends the run with exit 2.
  virtual Status prepare() = 0;

  // Before every iteration, outside the timer: every in-place tensor restored from the copy of its input, every
  // other output filled with 0xFF bytes (a float32 NaN), so that every iteration starts from the same state and an
  // output the op does not write reads NaN. Returns once the device has done it.
  virtual void reset() = 0;

  // The op body of one iteration, inside the device timer; returns once the device has finished it, so that the
  // host wall-clock time the driver takes around this call covers the timed device work. NotImplemented ends the
  // run with exit 2. Never called under --selftest skip-op, so a body that is not implemented does not end a
  // skip-op run (which then exits 0), while a prepare that is not implemented does.
  virtual Status body() = 0;

  // The device time of the last body, in milliseconds.
  virtual double device_ms() = 0;

  // Every guarded buffer with its two guard regions as the device holds them now, in the order the buffers were
  // created (the scratch buffers of prepare last).
  virtual std::vector<GuardRegions> guards() = 0;

  // Output `index` (of case_.expected()) as the device holds it now, float32: bytes is resized to the output's size
  // and overwritten, so that its memory is reused from one launch to the next.
  virtual void download(size_t index, std::vector<std::byte>& bytes) = 0;

  // Input `index` (of case_.inputs()) as the device holds it now, its own element type: bytes is resized to the
  // input's size and overwritten. Called once per input that is not in place, after the last launch (after the last
  // reset under --selftest skip-op), for the check of the inputs.
  virtual void download_input(size_t index, std::vector<std::byte>& bytes) = 0;

  // What the device stores of input `index` beyond its elements (bk_tt: the padding of its tiles) compared with what
  // was uploaded, right after download_input of the same input: empty when it is unchanged or there is none (the
  // default), else the difference in one line, e.g. "differs from its uploaded tiles in their padding ...". The check
  // of the inputs ends the run with it like a changed element.
  virtual std::string input_padding_problem(size_t /*index*/) { return {}; }

  // The UUID of the card the run computes on (bk/power_state.h), for reading its performance state; nothing when the
  // backend cannot tell (the run then records why).
  virtual std::optional<DeviceUuid> device_uuid() = 0;

  // Work of the runner's own on the card in measurement mode (--measure, below), on buffers of its own and outside both
  // timers, so that the card is in the state it measures in (bk_vk: backends/vulkan/busy.h): the lead-in before the
  // first timed launch (lead_in true) and work between the launches of a timed run. start_busy submits a stretch of
  // it, not waited for, and returns whether the backend has such work; finish_busy returns once the stretch has
  // finished on the device. The driver calls start_busy only in measurement mode, finish_busy after each stretch of
  // the lead-in and before each reset, so that no stretch runs at a reset or in the timed interval; bk_vk's body also
  // refuses to run while one does. By default there is none (bk_cuda: its lead-in is warm-up launches).
  virtual bool start_busy(bool /*lead_in*/) { return false; }
  virtual void finish_busy() {}
  // The stretches of that work submitted so far, for timing.json (power_state's busy_stretches).
  virtual int busy_stretches() const { return 0; }

  // Closes the device once the last launch is checked, before the outputs are written, so that what only closing
  // shows can still end the run with exit 1 (bk_vk: a validation message of the device's destruction). The calls
  // above are not made after it. By default nothing: destruction closes the device.
  virtual void close() {}

  // The specialization constants of the pipelines the run created, for timing.json's "spec" (bk_vk); valid after
  // close.
  virtual std::vector<ShaderSpec> specialization() const { return {}; }
};

// The device side of a runner. Each call but describe opens the device and closes it again before it returns
// (open_iterations: when the object it returns is destroyed), on every path, errors included; the driver calls none
// of them for list, a stub, a usage error or a case that fails its checks, and for describe only describe.
class Backend {
 public:
  virtual ~Backend() = default;

  // The info command: device facts as "key: value" lines, keys of lowercase letters, digits and _.
  virtual void info(std::ostream& out) = 0;

  // The describe command (a runner with Runner::describe): what the registration of variant says about its device
  // tensors, read from the registration alone; it opens no device and reads no case. Never called for a runner
  // without the command.
  virtual Description describe(const Variant& variant) const;

  // A run of passthrough, passthrough_bf16 (bk_tt: its device tensors bfloat16) or zeros, the kinds without an op
  // body, which prove the buffer path before any kernel: one device buffer per input and per output, each
  // zero-filled when allocated, an in-place output sharing its input's buffer (CONTEXT §6); the inputs uploaded; then
  // every output buffer filled, with its fp32 expected values (passthrough and passthrough_bf16, expected in the order
  // of case_.expected()) or with zeros, and downloaded. Returns the outputs, float32, in the order of
  // case_.expected(). No op runs, so nothing is checked after it: no launch, and the guards a backend may place
  // (sharing the buffers of the iteration path) are written by nothing but the runner's own fills of exactly the
  // payload. args is the run's command line (bk_tt: its --out, where the TT runtime's files of the run go).
  virtual std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                             const std::vector<HostTensor>& expected, const RunArgs& args) = 0;

  // A run on the iteration path (Iterations) of variant, with the inputs in the order of case_.inputs(), for the
  // command line args (its --selftest and, for bk_vk, its --spec). The op body is the kernel's
  // (variant.registration); a variant of another kind comes here only under --selftest skip-op, which leaves the
  // body out, and has none.
  virtual std::unique_ptr<Iterations> open_iterations(const Case& case_, const Variant& variant,
                                                      const std::vector<HostTensor>& inputs, const RunArgs& args) = 0;
};

// Runs the command line of CONTEXT §7 and returns the exit code: 0 success; 2 not implemented (a stub, or a
// kernel whose prepare or launch says so), with "BK_NOT_IMPLEMENTED op=<op> variant=<v>" as the last line of
// stderr; 1 any other outcome (a registration problem found at start-up, a usage error, an unregistered (op,
// variant), a case that fails its checks, a device or file error, a check after a launch that fails: a changed
// guard, or a deterministic kernel's output that differs between launches; an input changed at the end of the run),
// with "<runner>: error: <reason>" as the last line of stderr.
//
// describe (Runner::describe) prints Backend::describe of every variant, in the order of list, as one
// "<op> <variant> <key>: <value>" line per key; with <op> --variant <v>, that variant's as "<key>: <value>" lines
// (an unregistered pair is an error, exit 1). Like list, it opens no device.
//
// The checks after every launch of a kernel run, warm-up launches included, outside the device timer and the host
// wall clock (launch_checks.h): every guard (bk/guard.h), then every output downloaded. The output of a kernel
// registered deterministic must be bit-identical to its output after the first launch (a run of a single launch,
// --warmup 0 --iters 1, has nothing to compare it with). For a nondeterministic one the driver keeps, per output
// element, the minimum and the maximum over all launches, NaN where any launch gave a value that is not finite, and
// writes them as <name>.min.npy and <name>.max.npy (float32, the output's shape) next to <name>.npy, the last
// launch's output, before timing.json. A run without launches (passthrough, zeros, and every kind under --selftest
// skip-op) writes no envelope; a skip-op run checks its guards once, after its last reset.
//
// The card's performance state, for a timed run (not under --selftest skip-op, which times nothing) of a runner with
// Runner::power_state (bk_cuda, bk_vk; bk_tt's timing.json has neither "measure" nor power_state): read through NVML
// (bk/power_state.h) before the first timed launch and after each timed launch, outside the device timer and the host
// wall clock (about 1 us each), and written to timing.json as "power_state" with "comparable": whether every one of
// those samples counts and has a memory clock of at least kMinMemClockRatio of the card's maximum (the core clock is
// recorded, not certified: bk/power_state.h). A state that cannot be read never fails the run: "power_state" then
// gives the reason and "comparable" is false. It qualifies the times, not the outputs. NVML refreshes what it reports
// about every 0.5 s (measured, driver 580.196.11), so a sample can show the state of up to that long before, the idle
// state of the card before the run included: a sample counts only when taken kNvmlRefresh or more after the reader
// opened, and a run with a sample that does not count is not comparable ("reason": its state at the timed launches
// was not observed). A lower state shorter than a refresh can go unseen.
//
// Measurement mode (--measure, bk_cuda and bk_vk; off by default, and never on in the harness's correctness runs):
// after the requested warm-up launches and just before the first timed one, a lead-in that lasts until a sample counts
// and has the reference memory clock, or kLeadInTimeout passes, so that every sample of the timed launches counts; a
// run that times out goes on, and is not comparable unless its samples say otherwise. bk_vk's lead-in is stretches
// of its own work (Iterations::start_busy), which it also does between the launches of the timed run (placed before
// the warm-up instead, the lead-in left bk_vk's op00_saxpy n4x at P3 in 5 of 7 runs from an idle card; placed here,
// the state held in every run whose lead-in reached it, 7 of 8, the eighth timing out: driver 580.196.11). bk_cuda's,
// a backend without such work, is warm-up launches of the op itself (a time-based warm-up): each with the reset, the
// op body and the checks of a requested warm-up launch, outside the timers; the checks number every launch of the
// run in order, requested warm-up, added warm-up and timed, so "launch 1" is the first requested one and the input
// check names the last launch's number. "measure" in timing.json says whether the mode was on, and "power_state"
// what it did: the lead-in's outcome and length, the stretches of the backend's own work, and the warm-up launches
// it added. With the mode off nothing is done before or between the launches (lead-in "off", 0, 0, 0) and the launch
// counts are exactly --warmup and --iters; the state is still sampled and recorded, and since the first timed sample
// is then taken within kNvmlRefresh of the reader's opening unless the warm-up lasts longer, such a run is mostly not
// comparable.
//
// The check of the inputs, once per run on the iteration path (a kernel in every mode, and every kind under
// --selftest skip-op), after the checks of the last launch (of the last reset under skip-op), outside the timers:
// every input that is not in place (CONTEXT §6: an in-place tensor is written on purpose, and the comparison of its
// output judges it) is downloaded and compared byte for byte with the values uploaded; a difference ends the run with
// exit 1, naming the input and its first changed element. Inputs are not restored between launches, so a store in
// any launch, prepare included, is still there at the end, unless a later store put the same bytes back, which is
// not detected. An input of no elements has nothing to compare. passthrough and zeros without skip-op run no op code
// on the device and are not checked.
int run_runner(int argc, char** argv, const Runner& runner, Backend& backend);

}  // namespace bk
