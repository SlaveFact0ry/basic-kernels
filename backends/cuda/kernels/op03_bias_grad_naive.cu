// dout [rows, cols], db [cols]
__global__ void op03_bias_grad_naive(int rows, int cols, const float* dout, float* db) {

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cols){
    float sum_db = 0;
    for (int j = 0; j < rows ; j++) sum_db += dout[j * cols + i];
    db[i] = sum_db;
  }
}

