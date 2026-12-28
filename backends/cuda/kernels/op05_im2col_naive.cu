// x [n, c, h, w], col [n * out_h * out_w, c * filter_h * filter_w]
__global__ void op05_im2col_naive(int n, int c, int h, int w, int filter_h, int filter_w, int stride, int pad,
                                  const float* x, float* col) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  int out_h = (h + 2 * pad - filter_h)/stride +1;
  int out_w = (w + 2 * pad - filter_w)/stride +1;

  if (i < n * c * out_h * out_w * filter_h * filter_w ){

    int n_ = i / (out_w * out_h * c * filter_h * filter_w );
    int c_ = (i % (filter_h * filter_w * c )) / (filter_h * filter_w);
    int filter_idx = ((i % (out_w * out_h * c * filter_h * filter_w )) / (filter_h * filter_w * c));
    int filter_start_h = (filter_idx / out_w) * stride - pad;
    int filter_start_w = (filter_idx % out_w) * stride - pad;
    int idx_in_filter = (i % (filter_h * filter_w * c)) % (filter_h * filter_w);
    int y_ = filter_start_h + idx_in_filter / filter_w;
    int x_ = filter_start_w + idx_in_filter % filter_w;

    if (y_ < 0 || y_ >= h || x_ < 0 || x_ >= w) col[i] = 0;
    else col[i] = x[n_ * (c * h * w) + c_ * (h * w) + y_ * w + x_];

  }

}
