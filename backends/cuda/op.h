// What a per-op CUDA host file (host/<op>_<variant>.cu) includes: the context its host functions are given, the
// entry a kernel variant registers and the macro that registers it. The host file says how to launch the op (grid,
// block, shared memory, kernel order); the runner does everything else (buffers, transfers, restoring and
// poisoning between iterations, the timer, the launch error check).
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

// A tensor of the case in device memory: its manifest name, element type and shape, and its buffer.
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
  void* data_;  // nullptr for a tensor without elements
};

// What prepare and launch are given. A name that the case does not have, a param that is missing or of another
// type, and alloc outside prepare are errors: the runner exits 1 with the reason.
class OpCtx {
 public:
  // An input by its manifest name, read-only. An in-place tensor (a name in the manifest's inputs and expected,
  // CONTEXT §6) is an input and an output: in() and out() give the same buffer.
  virtual const Tensor& in(std::string_view name) const = 0;

  // An output by its manifest name, float32. At the start of every iteration an in-place output holds its input's
  // values and every other output holds 0xFF bytes (a float32 NaN): the op writes all of its outputs, and any
  // initialisation they need (zero-filling before an accumulation) is part of the op, inside the timer.
  virtual Tensor& out(std::string_view name) = 0;

  // A param of the manifest as float32 (an integer or a real number within its range) or as int64 (an integer).
  virtual float param_f32(std::string_view name) const = 0;
  virtual int64_t param_i64(std::string_view name) const = 0;

  // A scratch device buffer of `bytes` bytes under name, zero-filled when created and then left as the op leaves
  // it (no restore, no poison). Created in prepare only, so that no allocation is timed; launch gets the same
  // buffer by the same name and size.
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
