#include "op.h"

__global__ void op04_gemm_tn_naive(int k, int m, int n, const float* a, const float* b, float* c);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& a = c.in("a");  // [k, m]
  const auto& b = c.in("b");  // [k, n]
  const int k = static_cast<int>(a.shape()[0]);
  const int m = static_cast<int>(a.shape()[1]);
  const int n = static_cast<int>(b.shape()[1]);
  constexpr int kblock = 256;
  const dim3 block(kblock);
  const dim3 grid(bk::div_up(m * n , kblock));
  op04_gemm_tn_naive<<<grid, block, 0, c.stream()>>>(k, m, n, a.f32(), b.f32(), c.out("c").f32());  // c [m, n]
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op04_gemm_tn, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
