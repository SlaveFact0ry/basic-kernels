// op00_saxpy, variant naive: y = a * x + y, one thread per element. The harness's check op (CONTEXT §5): simple
// and unoptimised on purpose. Launched by host/op00_saxpy_naive.cu; nvcc contracts a * x[i] + y[i] into one fused
// multiply-add, one rounding instead of two, which the fp32 tolerance accepts.
__global__ void op00_saxpy_naive(int n, float a, const float* x, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}
