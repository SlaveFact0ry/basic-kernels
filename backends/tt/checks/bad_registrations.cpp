// Registrations that the runner must refuse when it starts. backends/tt/CMakeLists.txt builds a copy of the real runner
// with this file added (bk_tt_bad_registrations_runner, started through its launcher bk_tt_bad_registrations); its
// test, bad_registrations.cmake, expects `list` to exit 1 with one error line for each registration below and nothing
// on stdout. The build function is never called.
#include <cmath>

#include "op.h"

using tt::DataFormat;
using Fidelity = tt::tt_metal::MathFidelity;  // the global MathFidelity of the TT headers is deprecated

static bk::Status build(bk::tt::OpCtx&) { return bk::Status::Ok; }

// The rules of every runner.
// The same (op, variant) twice: a duplicate in one file compiles, as one in two files does.
BK_REGISTER_TT(
    op00_saxpy, twice, build,
    {.precision = "bf16", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float16_b});
BK_REGISTER_TT(
    op00_saxpy, twice, build,
    {.precision = "bf16", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float16_b});

// An op that ops.def does not list, and one that it lists without the TT backend.
BK_REGISTER_TT(
    op99_unknown, naive, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});
BK_REGISTER_TT(
    op05_col2im, naive, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});

// The variant names of the runner's own kinds.
BK_REGISTER_TT(
    op01_relu_fwd, stub, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});
BK_REGISTER_TT(
    op01_relu_fwd, passthrough, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});
BK_REGISTER_TT(
    op01_relu_fwd, passthrough_bf16, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});
BK_REGISTER_TT(
    op01_relu_fwd, zeros, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});

// A tolerance key without its precision or its determinism.
BK_REGISTER_TT(op02_softmax_ce, no_precision, build,
               {.deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});
BK_REGISTER_TT(op02_softmax_ce, no_determinism, build,
               {.precision = "fp32", .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});

// A registration without the function that builds the op.
BK_REGISTER_TT(
    op02_softmax_ce, no_build, nullptr,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Float32});

// The TT fields.
// No math fidelity, and the one that is none.
BK_REGISTER_TT(op03_bn_fwd, no_math_fidelity, build,
               {.precision = "fp32", .deterministic = true, .format = DataFormat::Float32});
BK_REGISTER_TT(
    op03_bn_fwd, math_fidelity_invalid, build,
    {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::Invalid, .format = DataFormat::Float32});

// No format, and a format whose inputs the harness does not prepare, as the default and as a tensor's own.
BK_REGISTER_TT(op03_bn_fwd, no_format, build,
               {.precision = "fp32", .deterministic = true, .math_fidelity = Fidelity::HiFi4});
BK_REGISTER_TT(
    op03_bn_fwd, format_bfp8, build,
    {.precision = "bf16", .deterministic = true, .math_fidelity = Fidelity::HiFi4, .format = DataFormat::Bfp8_b});
BK_REGISTER_TT(op03_bn_fwd, formats_bfp8, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float16_b,
                .formats = {{"x", DataFormat::Bfp8_b}}});

// A tensor name that is not a name, and one given twice, in .formats and in .padding.
BK_REGISTER_TT(op03_bn_bwd, formats_bad_name, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"d-x", DataFormat::Float32}}});
BK_REGISTER_TT(op03_bn_bwd, formats_twice, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"x", DataFormat::Float32}, {"x", DataFormat::Float16_b}}});
BK_REGISTER_TT(op03_bn_bwd, padding_bad_name, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .padding = {{"x.0", 0.0}}});
BK_REGISTER_TT(op03_bn_bwd, padding_twice, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .padding = {{"x", 0.0}, {"x", 1.0}}});

// Padding values: NaN; inexact in the Float16_b that .formats gives the tensor; inexact in the Int32 it gives the
// labels; for a tensor without its own format, exact neither in .format nor in Int32.
BK_REGISTER_TT(op02_softmax_ce, padding_nan, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .padding = {{"x", NAN}}});
BK_REGISTER_TT(op02_softmax_ce, padding_not_bf16, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"x", DataFormat::Float16_b}},
                .padding = {{"x", 1.00390625}}});
BK_REGISTER_TT(op02_softmax_ce, padding_not_int32, build,
               {.precision = "fp32",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float32,
                .formats = {{"t", DataFormat::Int32}},
                .padding = {{"t", 0.5}}});
BK_REGISTER_TT(op02_softmax_ce, padding_neither, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = Fidelity::HiFi4,
                .format = DataFormat::Float16_b,
                .padding = {{"x", 0.1}}});
