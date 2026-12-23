#include "op.h"

__global__ void op01_adam_naive(int n, float* p, const float* g, float* m, float* v, float lr_t, float one_minus_beta1, float one_minus_beta2);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("p").numel());
  constexpr int kBlock = 256;  // host setting: block size
  op01_adam_naive<<<bk::div_up(n, kBlock), kBlock, 0, c.stream()>>>(n, c.out("p").f32(), c.in("g").f32(), c.out("m").f32(), c.out("v").f32(), c.param_f32("lr_t"), c.param_f32("one_minus_beta1"), c.param_f32("one_minus_beta2"));
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_adam, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
