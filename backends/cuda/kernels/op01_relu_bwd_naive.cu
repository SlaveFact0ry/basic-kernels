
__global__ void op01_relu_bwd_naive(int n, const float* x, const float* dout, float* dx) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n) dx[i] = (x[i] <= 0) ? 0.0f : dout[i];
}
