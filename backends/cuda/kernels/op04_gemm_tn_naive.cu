// a [k, m], b [k, n], c [m, n]
__global__ void op04_gemm_tn_naive(int k, int m, int n, const float* a, const float* b, float* c) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < m * n){
    float acc = 0;
    for (int j = 0; j < k; j++)acc += a[m * j + i / n] * b[n * j + i % n];
    c[i] = acc;
    }
}


