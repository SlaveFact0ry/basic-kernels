// What a per-op CUDA host file (host/<op>_<variant>.cu) includes: the entry a kernel variant registers and the
// macro that registers it. The host file says how to launch the op (grid, block, shared memory, kernel order); the
// runner does everything else (buffers, transfers, restoring and poisoning between iterations, the timer).
#pragma once

#include <string_view>

#include "bk/registry.h"
#include "bk/status.h"

namespace bk::cuda {

class OpCtx;  // the op's tensors, params and stream, handed to prepare and launch

// The host functions of one kernel variant. launch runs the op body in every iteration, inside the device timer;
// prepare, when given, runs once before the iterations, outside it. NotImplemented from either ends the run like
// a stub.
struct Entry {
  Status (*prepare)(OpCtx&) = nullptr;
  Status (*launch)(OpCtx&) = nullptr;
};

// The registration that BK_REGISTER_CUDA defines.
struct Registration : bk::Registration {
  Registration(std::string_view op, std::string_view variant, Entry entry, VariantInfo info, std::string_view file,
               int line)
      : bk::Registration(op, variant, info, file, line), entry(entry) {}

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
// registered twice, and a missing .precision or .deterministic.
#define BK_REGISTER_CUDA(op, variant, ...) BK_DEFINE_REGISTRATION(::bk::cuda::Registration, op, variant, __VA_ARGS__)
