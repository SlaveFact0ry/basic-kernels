// a [m, k], b [n, k], c [m, n]

__global__ void op04_gemm_nt_naive(int m, int n, int k, const float* a, const float* b, float* c) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < m * n){
    float acc = 0;
    for (int j = 0; j < k; j++)acc += a[j + (i / n) * k] * b[j + (i % n) * k];
    c[i] = acc;
  }
}
