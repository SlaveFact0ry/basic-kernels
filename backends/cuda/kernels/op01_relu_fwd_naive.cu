
__global__ void op01_relu_fwd_naive(int n, const float* x, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n) y[i] = (x[i] <= 0) ? 0.0f : x[i];
}
