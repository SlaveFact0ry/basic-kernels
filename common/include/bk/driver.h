// The driver shared by the runners: a runner's main() names its backend, gives its device side, and hands over its
// command line. The driver implements the command line, the registry checks, the case I/O and the outputs; the
// backend does the device work only.
#pragma once

#include <ostream>
#include <string_view>
#include <vector>

#include "bk/case.h"
#include "bk/registry.h"
#include "bk/tensor.h"

namespace bk {

// What the driver needs to know about a runner's backend.
struct Runner {
  std::string_view backend;   // "cuda", "vk" or "tt": the runner is bk_<backend> (CONTEXT §7)
  unsigned ops_bit;           // the backend's bit in ops.def: kCuda, kVk or kTt (bk/registry.h)
  bool spec = false;          // accepts --spec (bk_vk only)
  bool drop_barrier = false;  // accepts --selftest drop-barrier (bk_vk only)
};

// The device side of a runner. Each call opens the device and closes it again before it returns, on every path,
// errors included; the driver calls none of them for list, a stub, a usage error or a case that fails its checks.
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
};

// Runs the command line of CONTEXT §7 and returns the exit code: 0 success; 2 not implemented, with
// "BK_NOT_IMPLEMENTED op=<op> variant=<v>" as the last line of stderr; 1 any other outcome (a registration problem
// found at start-up, a usage error, an unregistered (op, variant), a case that fails its checks, a device or file
// error), with "<runner>: error: <reason>" as the last line of stderr.
int run_runner(int argc, char** argv, const Runner& runner, Backend& backend);

}  // namespace bk
