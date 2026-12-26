// x [n, c, h, w], gamma [c], beta [c], out [n, c, h, w], mean [c], var [c]
__global__ void op03_bn_fwd_naive(int n, int c, int h, int w, const float* x,
                                    float* mean, float* var) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  if(i < c){

    float sum = 0;
    for (int j = 0; j < n; j++)
    for (int k = 0; k < h * w; k++) {sum += x[ j * (c * h * w) + i * (h * w) + k ];}
    mean[i] = sum / (n * h * w);

    float sumv = 0;
    for (int j = 0; j < n; j++)
    for (int k = 0; k < h * w; k++) {sumv += (x[ j * (c * h * w) + i * (h * w) + k ] - mean[i]) * (x[ j * (c * h * w) + i * (h * w) + k ] - mean[i]);}
    var[i] = sumv / (n * h * w);
  }
}
__global__ void op03_bn_fwd_naive_out(int n, int c, int h, int w, const float* x, const float* gamma,
  const float* beta, const float* mean, const float* var, float* out) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * c * h * w){
    int c_ = (i % (c * h * w)) / (h * w);
    float xc = x[i] - mean[c_];
    float std = sqrtf(var[c_] + 10e-7f);
    float xn = xc / std;
    out[i] = gamma[c_] * xn + beta[c_];
  }
}


