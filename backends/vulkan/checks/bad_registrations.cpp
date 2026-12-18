// Registrations that the runner must refuse when it starts. backends/vulkan/CMakeLists.txt builds a copy of bk_vk
// with this file added (bk_vk_bad_registrations); its test, bad_registrations.cmake, expects `list` to exit 1 with
// one error line for each problem below and nothing on stdout. The run function is never called.
#include "op.h"

static bk::Status run(bk::vk::OpCtx&) { return bk::Status::Ok; }

// The same (op, variant) twice: a duplicate in one file compiles, as one in two files does.
BK_REGISTER_VK(op00_saxpy, twice, run, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op00_saxpy, twice, run, {.precision = "fp32", .deterministic = true});

// An op that ops.def does not list.
BK_REGISTER_VK(op99_unknown, naive, run, {.precision = "fp32", .deterministic = true});

// The variant names of the runner's own kinds.
BK_REGISTER_VK(op01_relu_fwd, stub, run, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, passthrough, run, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, passthrough_bf16, run, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, zeros, run, {.precision = "fp32", .deterministic = true});

// A tolerance key without its precision or its determinism.
BK_REGISTER_VK(op02_softmax_ce, no_precision, run, {.deterministic = true});
BK_REGISTER_VK(op02_softmax_ce, no_determinism, run, {.precision = "fp32"});

// A registration without the function that runs the op.
BK_REGISTER_VK(op02_softmax_ce, no_run, nullptr, {.precision = "fp32", .deterministic = true});
