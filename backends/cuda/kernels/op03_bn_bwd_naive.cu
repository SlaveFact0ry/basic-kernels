// x [n, c, h, w], gamma [c], dout [n, c, h, w], mean [c], var [c], dx [n, c, h, w], dgamma [c], dbeta [c]
__global__ void op03_bn_bwd_naive(int n, int c, int h, int w, const float* x, const float* gamma, const float* dout,
                                  const float* mean, const float* var, float* dgamma, float* dbeta,
                                  float* dvar, float* dmu) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  float dstd_sum = 0;
  float dbeta_sum = 0;
  float dgamma_sum = 0;

  if (i < c) {
    float std = sqrtf(var[i] + 10e-7f);
    for(int j = 0; j < n; j ++){
      for(int k = 0; k < h * w; k ++ ){
        dbeta_sum += dout[(c * h * w) * j + i * (h * w) + k];
        dgamma_sum += (x[(c * h * w) * j + i * (h * w) + k] - mean[i]) / std * dout[(c * h * w) * j + i * (h * w) + k];
        dstd_sum += (((gamma[i] * dout[(c * h * w) * j + i * (h * w) + k]) * (x[(c * h * w) * j + i * (h * w) + k] - mean[i])) / (std * std));

      }
    }
    float dstd = -dstd_sum;
    float dvar_c = 0.5f * dstd / std;
    dvar[i] = dvar_c;
    dbeta[i] = dbeta_sum;
    dgamma[i] = dgamma_sum;

    float dmu_sum = 0;

    for(int j = 0; j < n; j ++)
    for(int k = 0; k < h * w; k ++ ){
        float xc = x[(c * h * w) * j + i * (h * w) + k] - mean[i];
        float dxc = (gamma[i] * dout[(c * h * w) * j + i * (h * w) + k]) / std;
        dxc += (2.0f / (n * h * w) ) * xc * dvar_c;
        dmu_sum += dxc;
      }
      dmu[i] = dmu_sum;
  }


}
__global__ void op03_bn_bwd_naive_dx(int n, int c, int h, int w, const float* x, const float* gamma, const float* dout,
  const float* mean, const float* var, const float* dvar, const float* dmu,
  float* dx) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n * c * h * w){
    int c_ = (i % (c * h * w)) / (h * w);
    float std = sqrtf(var[c_] + 10e-7f);
    float dxn = gamma[c_] * dout[i];
    float dxc = dxn / std;
    float xc = x[i] - mean[c_];
    dxc += (2.0f / (n * h * w) ) * xc * dvar[c_];

    dx[i] = dxc - dmu[c_] / (n * h * w);

  }

  }
