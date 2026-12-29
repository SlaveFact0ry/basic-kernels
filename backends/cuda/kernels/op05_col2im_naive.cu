// dcol [n * out_h * out_w, c * filter_h * filter_w], dx [n, c, h, w]
__global__ void op05_col2im_naive(int n, int c, int h, int w, int filter_h, int filter_w, int stride, int pad,
                                  const float* dcol, float* dx) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  int out_h = (h + 2 * pad - filter_h)/stride +1;
  int out_w = (w + 2 * pad - filter_w)/stride +1;

  if (i < n * c * h * w ){

    int n_idx = i / (c * h * w);
    int c_idx = (i % (c * h * w) / (h * w));
    int h_idx =  (i % (c * h * w) % (h * w)) / w;
    int w_idx = (i % (c * h * w) % (h * w)) % w;

    int n_size = c * filter_h * filter_w * out_h * out_w;
    int c_size = filter_h * filter_w;
    int f_size = filter_h * filter_w * c;


    float acc = 0;
    for (int f_idx = 0; f_idx < out_h * out_w; f_idx++){

      int filter_start_h = (f_idx / out_w) * stride - pad;
      int filter_start_w = (f_idx % out_w) * stride - pad;

      if( filter_start_w <= w_idx  && w_idx < filter_start_w + filter_w  && filter_start_h <= h_idx && h_idx < filter_start_h + filter_h){

        int h_in_filter = h_idx - filter_start_h;
        int w_in_filter = w_idx - filter_start_w;
        acc += dcol[n_idx * n_size + c_idx * c_size + f_idx * f_size + h_in_filter * filter_w + w_in_filter];
      }
    }
    dx[i] = acc;
  }
}
