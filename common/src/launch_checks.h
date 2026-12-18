// The checks after every launch of a kernel run (driver.h), private to common/src/: the guards of every buffer
// (bk/guard.h), then every output, against the first launch's (a kernel registered deterministic) or into its
// envelope (registered nondeterministic); and once, after the last launch, the inputs against the values uploaded.
// The driver calls them outside the device timer and the host wall clock.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bk/case.h"
#include "bk/driver.h"
#include "bk/registry.h"
#include "bk/tensor.h"

namespace bk {

// What a run on the iteration path writes: the outputs of its last launch (of its last reset under --selftest
// skip-op), and for a nondeterministic kernel each output's minimum and maximum over every launch (empty
// otherwise), all in the order of case_.expected().
struct RunOutputs {
  std::vector<HostTensor> last;
  std::vector<HostTensor> min, max;
};

class LaunchChecks {
 public:
  LaunchChecks(const Case& case_, const Variant& variant);

  // After launch number `launch` (1 for the first, warm-up launches counted): every guard, then every output, each
  // downloaded once. Throws Error "<op> <variant>: launch <n>: <problem>" for a changed guard or, deterministic, an
  // output that is not bit-identical to the first launch's.
  void after_launch(Iterations& device, int64_t launch);

  // A run without launches (--selftest skip-op), after its last reset: every guard, and the outputs as they are.
  void after_reset(Iterations& device);

  // After the last launch (after_launch) or after_reset, once: every input that is not in place downloaded and
  // compared byte for byte with inputs (the values uploaded, in the order of case_.inputs()). Throws Error
  // "<op> <variant>: <when>: input '<name>' differs from its uploaded values, ..." naming the first changed element
  // of the first input that changed.
  void check_inputs(Iterations& device, const std::vector<HostTensor>& inputs, const std::string& when) const;

  // The outputs to write, moved out: call once, after the last launch or after_reset.
  RunOutputs take();

 private:
  void check_guards(Iterations& device, const std::string& when) const;
  void download(Iterations& device, size_t index);
  void check_identical(size_t index, int64_t launch) const;
  void update_envelope(size_t index, bool first);

  const Case& case_;
  std::string what_;  // "<op> <variant>", for the messages
  bool deterministic_;
  bool launched_ = false;
  std::vector<HostTensor> last_;   // each output as last downloaded
  std::vector<HostTensor> first_;  // deterministic: each output after the first launch
  // Nondeterministic: per output element the minimum and the maximum over the launches so far, NaN where a launch
  // gave a value that is not finite.
  std::vector<std::vector<float>> min_, max_;
};

}  // namespace bk
