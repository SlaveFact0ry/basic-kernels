
__global__ void op01_adam_naive(int n, float* p, const float* g, float* m, float* v, float lr_t, float one_minus_beta1, float one_minus_beta2){
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n) {
    m[i] += one_minus_beta1 * (g[i] - m[i]);
    v[i] += one_minus_beta2 * (g[i] * g[i] - v[i]);
    p[i] -= lr_t * m[i] / (sqrt(v[i]) + 1e-7f);
  }
}
