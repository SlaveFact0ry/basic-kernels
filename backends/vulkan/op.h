// What a per-op Vulkan host file (host/<op>_<variant>.cpp) includes: the entry a kernel variant registers and the
// macro that registers it.
#pragma once

#include <string_view>

#include "bk/div_up.h"
#include "bk/registry.h"
#include "bk/status.h"

namespace bk::vk {

// What a host file's run function is given: the case's tensors on the device, its params, the pipelines and
// descriptor sets of its shaders, and the command buffers it begins, submits and waits for. Declared here for the
// registration; the runner defines it with its iteration path, which bk_vk does not have yet: running a kernel
// variant exits 1, "not implemented in this runner yet".
class OpCtx;

// The host function of a kernel variant: records, submits and waits for the op body of one iteration. Returns
// NotImplemented to end the run like a stub (exit 2).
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
