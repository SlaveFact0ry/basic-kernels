#include "op.h"

__global__ void op03_bias_grad_naive(int rows, int cols, const float* dout, float* db);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& dout = c.in("dout");  // [rows, cols]
  const int rows = static_cast<int>(dout.shape()[0]);
  const int cols = static_cast<int>(dout.shape()[1]);
  constexpr int kblock = 256;
  const dim3 block(kblock);
  const dim3 grid(bk::div_up(cols , kblock));   // host setting
  op03_bias_grad_naive<<<grid, block, 0, c.stream()>>>(rows, cols, dout.f32(), c.out("db").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op03_bias_grad, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
