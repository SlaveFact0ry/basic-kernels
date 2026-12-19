// Registrations that the runner must accept, with every TT field (backends/tt/op.h, VariantInfo), in a copy of the
// runner library (bk_tt_good_registrations_runner, loaded by its launcher bk_tt_good_registrations).
// good_registrations.cmake checks what `list` and `describe` print of the first four. The others fit the start-up
// checks but not op02_softmax_ce's cases, on purpose: tests/test_registry.py runs them on a case and expects the run to
// end before the device, naming the problem. The build function is never called.
#include <cmath>

#include "op.h"

using tt::DataFormat;
using Fidelity = tt::tt_metal::MathFidelity;  // the global MathFidelity of the TT headers is deprecated

static bk::Status build(bk::tt::OpCtx&) { return bk::Status::Ok; }

// The flat view, and a padding of -inf (a row maximum).
BK_REGISTER_TT(op01_relu_fwd, flat_neg_inf, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi2,
                .format = DataFormat::Float16_b,
                .view = bk::tt::View::Flat,
                .padding = {{"x", -INFINITY}}});

// Tensors of their own formats, the labels Int32 among them, and their padding values.
BK_REGISTER_TT(op02_softmax_ce, labels, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::LoFi,
                .format = DataFormat::Float32,
                .formats = {{"t", DataFormat::Int32}, {"dx", DataFormat::Float16_b}},
                .view = bk::tt::View::LastTwo,
                .padding = {{"t", -1}, {"x", 0.5}}});

// The Adam state in Float32 while the parameters are Float16_b (CONTEXT §1.3: the human decides it per variant); a
// padding value of many digits, and +inf.
BK_REGISTER_TT(op01_adam, state_fp32, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float16_b,
                .formats = {{"m", DataFormat::Float32}, {"v", DataFormat::Float32}},
                .padding = {{"m", 0.1f}, {"p", INFINITY}}});

// A nondeterministic variant: listed nondet (the tests find no tolerance key for it).
BK_REGISTER_TT(
    op03_bn_fwd, nondet, build,
    {.precision = "fp32", .deterministic = false, .math_fidelity = Fidelity::HiFi3, .format = DataFormat::Float32});

// Registrations that op02_softmax_ce's cases do not fit: a name that is not a tensor of the case, a format that does
// not fit a tensor's dtype (twice), a padding of an output, a precision that the case's formats contradict (twice),
// and padding values that are exact in some format but not in the tensor's (x is Float16_b by .format, t is int32).
BK_REGISTER_TT(op02_softmax_ce, not_a_tensor, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"q", DataFormat::Float32}}});
BK_REGISTER_TT(op02_softmax_ce, labels_as_float, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"t", DataFormat::Float32}}});
BK_REGISTER_TT(op02_softmax_ce, dx_as_int32, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"dx", DataFormat::Int32}}});
BK_REGISTER_TT(op02_softmax_ce, pads_an_output, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .padding = {{"dx", 1.0}}});
BK_REGISTER_TT(op02_softmax_ce, x_padding_not_bf16, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float16_b,
                .padding = {{"x", 257.0}}});
// The precision where only the case decides it (.format Float16_b, .formats giving tensors Float32): "bf16" while
// every float32 tensor of the case is Float32, and "fp32" while dx is still Float16_b.
BK_REGISTER_TT(op02_softmax_ce, precision_bf16_none_bf16, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float16_b,
                .formats = {{"x", DataFormat::Float32}, {"loss", DataFormat::Float32}, {"dx", DataFormat::Float32}}});
BK_REGISTER_TT(op02_softmax_ce, precision_fp32_dx_bf16, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float16_b,
                .formats = {{"x", DataFormat::Float32}, {"loss", DataFormat::Float32}}});
BK_REGISTER_TT(op02_softmax_ce, label_padding_not_int32, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .padding = {{"t", 0.5}}});
