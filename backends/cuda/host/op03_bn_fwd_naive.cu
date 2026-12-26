#include "op.h"

__global__ void op03_bn_fwd_naive(int n, int c, int h, int w, const float* x,  float* mean, float* var);
__global__ void op03_bn_fwd_naive_out(int n, int c, int h, int w, const float* x, const float* gamma,
                                      const float* beta, const float* mean, const float* var, float* out);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& x = c.in("x");  // [n, c, h, w]
  const int batch = static_cast<int>(x.shape()[0]);
  const int channels = static_cast<int>(x.shape()[1]);
  const int height = static_cast<int>(x.shape()[2]);
  const int width = static_cast<int>(x.shape()[3]);
  constexpr int kblock = 256;
  const dim3 grid_ch(bk::div_up(channels, kblock));
  const dim3 grid_el(bk::div_up(batch * channels * height * width, kblock));
  const dim3 block(kblock);

  op03_bn_fwd_naive<<<grid_ch, block, 0, c.stream()>>>(batch, channels, height, width, x.f32(),
                                                        c.out("mean").f32(),c.out("var").f32());

  op03_bn_fwd_naive_out<<<grid_el, block, 0, c.stream()>>>(batch, channels, height, width, x.f32(),
                                                            c.in("gamma").f32(), c.in("beta").f32(),
                                                            c.out("mean").f32(), c.out("var").f32(),
                                                            c.out("out").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op03_bn_fwd, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});

