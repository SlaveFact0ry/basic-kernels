// op00_saxpy, variant naive: how the kernel of kernels/op00_saxpy_naive.cu is launched. The pattern of a CUDA host
// file: declare the kernel, set the launch, register the variant. The "host setting" comments mark what the host
// file decides (CONTEXT §1.1); the runner does the buffers, the timer and the error checks.
#include "op.h"

__global__ void op00_saxpy_naive(int n, float a, const float* x, float* y);  // kernels/op00_saxpy_naive.cu

static bk::Status launch(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel());
  constexpr int kBlock = 256;  // host setting: block size
  op00_saxpy_naive<<<bk::div_up(n, kBlock), kBlock, 0, c.stream()>>>(n, c.param_f32("a"), c.in("x").f32(),
                                                                     c.out("y").f32());  // y is in-place
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
