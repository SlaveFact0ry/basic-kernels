// The driver shared by the runners: a runner's main() names its backend, gives its device side, and hands over its
// command line. The driver implements the command line, the registry checks, the case I/O, the iteration rules
// (counts, --selftest skip-op, the times and their medians) and the outputs; the backend does the device work only.
#pragma once

#include <memory>
#include <ostream>
#include <string_view>
#include <vector>

#include "bk/case.h"
#include "bk/registry.h"
#include "bk/status.h"
#include "bk/tensor.h"

namespace bk {

// What the driver needs to know about a runner's backend.
struct Runner {
  std::string_view backend;       // "cuda", "vk" or "tt": the runner is bk_<backend> (CONTEXT §7)
  unsigned ops_bit;               // the backend's bit in ops.def: kCuda, kVk or kTt (bk/registry.h)
  std::string_view device_timer;  // timing.json's "timer" of a kernel run: "cudaEvent", ... (CONTEXT §7)
  bool spec = false;              // accepts --spec (bk_vk only)
  bool drop_barrier = false;      // accepts --selftest drop-barrier (bk_vk only)
};

// The device side of one run on the iteration path: a kernel, or any kind but stub under --selftest skip-op. The
// backend opens it with the device and the buffers of the run (one per input and per output, each zero-filled when
// allocated, an in-place output sharing its input's buffer, CONTEXT §6; the inputs uploaded) and a device copy of
// every in-place tensor's input; destroying it frees them and closes the device, on every path. The driver calls
// prepare once, then for every iteration, warm-up and timed, reset and (unless --selftest skip-op leaves the op body
// out) body and device_ms, then outputs.
class Iterations {
 public:
  virtual ~Iterations() = default;

  // The one-time setup of the op, outside the timer (CUDA: the host file's prepare). NotImplemented ends the run
  // with exit 2.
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

  // The outputs as the last iteration left them, float32, in the order of case_.expected().
  virtual std::vector<HostTensor> outputs() = 0;
};

// The device side of a runner. Each call opens the device and closes it again before it returns (open_iterations:
// when the object it returns is destroyed), on every path, errors included; the driver calls none of them for list,
// a stub, a usage error or a case that fails its checks.
class Backend {
 public:
  virtual ~Backend() = default;

  // The info command: device facts as "key: value" lines, keys of lowercase letters, digits and _.
  virtual void info(std::ostream& out) = 0;

  // A run of passthrough or zeros, the kinds without an op body, which prove the buffer path before any kernel:
  // one device buffer per input and per output, each zero-filled when allocated, an in-place output sharing its
  // input's buffer (CONTEXT §6); the inputs uploaded; then every output buffer filled, with its fp32 expected
  // values (passthrough, expected in the order of case_.expected()) or with zeros, and downloaded. Returns the
  // outputs, float32, in the order of case_.expected().
  virtual std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                             const std::vector<HostTensor>& expected) = 0;

  // A run on the iteration path (Iterations) of variant, with the inputs in the order of case_.inputs(). The op
  // body is the kernel's (variant.registration); a variant of another kind comes here only under --selftest
  // skip-op, which leaves the body out, and has none.
  virtual std::unique_ptr<Iterations> open_iterations(const Case& case_, const Variant& variant,
                                                      const std::vector<HostTensor>& inputs) = 0;
};

// Runs the command line of CONTEXT §7 and returns the exit code: 0 success; 2 not implemented (a stub, or a
// kernel whose prepare or launch says so), with "BK_NOT_IMPLEMENTED op=<op> variant=<v>" as the last line of
// stderr; 1 any other outcome (a registration problem found at start-up, a usage error, an unregistered (op,
// variant), a case that fails its checks, a device or file error), with "<runner>: error: <reason>" as the last
// line of stderr.
int run_runner(int argc, char** argv, const Runner& runner, Backend& backend);

}  // namespace bk
