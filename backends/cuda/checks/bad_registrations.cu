// Registrations that the runner must refuse when it starts. backends/cuda/CMakeLists.txt builds a copy of bk_cuda
// with this file added (bk_cuda_bad_registrations); its test, bad_registrations.cmake, expects `list` to exit 1
// with one error line for each problem below and nothing on stdout. The launch function is never called.
#include "op.h"

static bk::Status launch(bk::cuda::OpCtx&) { return bk::Status::Ok; }

// The same (op, variant) twice: a duplicate in one file compiles, as one in two files does.
BK_REGISTER_CUDA(op00_saxpy, twice, {.launch = launch}, {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op00_saxpy, twice, {.launch = launch}, {.precision = "fp32", .deterministic = true});

// An op that ops.def does not list.
BK_REGISTER_CUDA(op99_unknown, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});

// The variant names of the runner's own kinds.
BK_REGISTER_CUDA(op01_relu_fwd, stub, {.launch = launch}, {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, passthrough, {.launch = launch}, {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, passthrough_bf16, {.launch = launch}, {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, zeros, {.launch = launch}, {.precision = "fp32", .deterministic = true});

// A tolerance key without its precision or its determinism.
BK_REGISTER_CUDA(op02_softmax_ce, no_precision, {.launch = launch}, {.deterministic = true});
BK_REGISTER_CUDA(op02_softmax_ce, no_determinism, {.launch = launch}, {.precision = "fp32"});

// An entry without the function that launches the op (prepare alone is not enough).
BK_REGISTER_CUDA(op02_softmax_ce, no_launch, {.prepare = launch}, {.precision = "fp32", .deterministic = true});
