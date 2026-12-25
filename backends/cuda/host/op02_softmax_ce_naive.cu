#include "op.h"

__global__ void op02_softmax_ce_naive(int batch, int classes, const float* x, const int* t, float* loss, float* dx, float* row_loss);
__global__ void op02_softmax_ce_naive_sum(int batch, const float* row_loss, float* loss);

static bk::Status prepare(bk::cuda::OpCtx& c){
  const int batch = static_cast<int>(c.in("x").shape()[0]);
  c.alloc("row_loss", batch * sizeof(float));
  return bk::Status::Ok;
}

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& x = c.in("x");  // [batch, classes]
  const int batch = static_cast<int>(x.shape()[0]);
  const int classes = static_cast<int>(x.shape()[1]);
  auto* row_loss = static_cast<float*>(c.alloc("row_loss", batch* sizeof(float)));
  constexpr int kblock = 256;
  const dim3 grid(bk::div_up(batch * classes, kblock));   // host setting
  const dim3 block(kblock);  // host setting
  op02_softmax_ce_naive<<<grid, block, 0, c.stream()>>>(batch, classes, x.f32(), c.in("t").i32(),
                                                        c.out("loss").f32(), c.out("dx").f32(), row_loss);
  op02_softmax_ce_naive_sum<<<1, 1, 0, c.stream()>>>(batch, row_loss, c.out("loss").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op02_softmax_ce, naive, {.prepare = prepare, .launch = launch}, {.precision = "fp32", .deterministic = true});
