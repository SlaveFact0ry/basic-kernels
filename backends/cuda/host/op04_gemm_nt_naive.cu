#include "op.h"

__global__ void op04_gemm_nt_naive(int m, int n, int k, const float* a, const float* b, float* c);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& a = c.in("a");  // [m, k]
  const auto& b = c.in("b");  // [n, k]
  const int m = static_cast<int>(a.shape()[0]);
  const int k = static_cast<int>(a.shape()[1]);
  const int n = static_cast<int>(b.shape()[0]);
  constexpr int kblock = 256;
  const dim3 block(kblock);
  const dim3 grid(bk::div_up(m * n , kblock));
  op04_gemm_nt_naive<<<grid, block, 0, c.stream()>>>(m, n, k, a.f32(), b.f32(), c.out("c").f32());  // c [m, n]
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op04_gemm_nt, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
