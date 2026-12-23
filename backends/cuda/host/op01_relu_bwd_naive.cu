#include "op.h"

__global__ void op01_relu_bwd_naive(int n, const float* x, const float* dout, float* dx);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel());
  constexpr int kBlock = 256;  // host setting: block size
  op01_relu_bwd_naive<<<bk::div_up(n, kBlock), kBlock, 0, c.stream()>>>(n, c.in("x").f32(), c.in("dout").f32(), c.out("dx").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_bwd, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
