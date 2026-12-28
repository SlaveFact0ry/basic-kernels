#include "op.h"

__global__ void op05_im2col_naive(int n, int c, int h, int w, int filter_h, int filter_w, int stride, int pad,
                                  const float* x, float* col);

static bk::Status launch(bk::cuda::OpCtx& c) {
  const auto& x = c.in("x");  // [n, c, h, w]
  const int batch = static_cast<int>(x.shape()[0]);
  const int channels = static_cast<int>(x.shape()[1]);
  const int height = static_cast<int>(x.shape()[2]);
  const int width = static_cast<int>(x.shape()[3]);
  const int filter_h = static_cast<int>(c.param_i64("filter_h"));
  const int filter_w = static_cast<int>(c.param_i64("filter_w"));
  const int stride = static_cast<int>(c.param_i64("stride"));
  const int pad = static_cast<int>(c.param_i64("pad"));
  constexpr int kblock = 256;
  const dim3 block(kblock);
  int out_h = (height + 2 * pad - filter_h)/stride +1;
  int out_w = (width + 2 * pad - filter_w)/stride +1;
  const dim3 grid(bk::div_up(batch * channels * out_h * out_w * filter_h * filter_w , kblock));
  op05_im2col_naive<<<grid, block, 0, c.stream()>>>(batch, channels, height, width, filter_h, filter_w, stride, pad,
                                                    x.f32(), c.out("col").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op05_im2col, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
