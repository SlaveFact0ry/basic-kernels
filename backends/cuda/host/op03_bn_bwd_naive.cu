#include "op.h"
__global__ void op03_bn_bwd_naive(int n, int c, int h, int w, const float* x, const float* gamma, const float* dout,
                                  const float* mean, const float* var, float* dgamma, float* dbeta,
                                  float* dvar, float* dmu);

__global__ void op03_bn_bwd_naive_dx(int n, int c, int h, int w, const float* x, const float* gamma, const float* dout,
                                      const float* mean, const float* var, const float* dvar, const float* dmu,
                                      float* dx);

static bk::Status prepare(bk::cuda::OpCtx& c) {
  const int channels = static_cast<int>(c.in("x").shape()[1]);
  c.alloc("dvar", channels * sizeof(float));
  c.alloc("dmu", channels * sizeof(float));
  return bk::Status::Ok;
}

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& x = c.in("x");  // [n, c, h, w]
  const int batch = static_cast<int>(x.shape()[0]);
  const int channels = static_cast<int>(x.shape()[1]);
  const int height = static_cast<int>(x.shape()[2]);
  const int width = static_cast<int>(x.shape()[3]);
  auto* dvar = static_cast<float*>(c.alloc("dvar", channels * sizeof(float)));
  auto* dmu = static_cast<float*>(c.alloc("dmu", channels * sizeof(float)));
  constexpr int kblock = 256;
  const dim3 grid_ch(bk::div_up(channels, kblock));
  const dim3 grid_el(bk::div_up(batch * channels * height * width, kblock));
  const dim3 block(kblock);
  op03_bn_bwd_naive<<<grid_ch, block, 0, c.stream()>>>(batch, channels, height, width, x.f32(), c.in("gamma").f32(),
                                                        c.in("dout").f32(), c.in("mean").f32(), c.in("var").f32(),
                                                        c.out("dgamma").f32(), c.out("dbeta").f32(), dvar, dmu);
  op03_bn_bwd_naive_dx<<<grid_el, block, 0, c.stream()>>>(batch, channels, height, width, x.f32(),
                                                          c.in("gamma").f32(), c.in("dout").f32(),
                                                          c.in("mean").f32(), c.in("var").f32(), dvar, dmu,
                                                          c.out("dx").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op03_bn_bwd, naive, {.prepare = prepare, .launch = launch}, {.precision = "fp32", .deterministic = true});
