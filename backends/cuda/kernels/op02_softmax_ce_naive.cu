// x [batch, classes], t [batch], loss [1], dx [batch, classes]
__global__ void op02_softmax_ce_naive(int batch, int classes, const float* x, const int* t, float* loss, float* dx, float* row_loss) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = i / classes;
  const int col = i % classes;

  if (i < batch * classes){

    float max = x[row * classes];
    for (int j = 1; j < classes; j++) {
      max  = fmaxf(max, x[row * classes + j]);
    }
    float x_;
    x_ = x[i] - max;

    float sum = 0;
    for (int j = 0; j < classes; j++) {
        sum += expf(x[row * classes + j] - max);
    }

    float y = expf(x_)/ sum;

    if (t[row] == col) dx[i] = y - 1;
    else dx[i] = y;
    dx[i] = dx[i] / batch;

    if (t[row] == col) row_loss[row] = -logf(y + 1e-7f);

  }
}
__global__ void op02_softmax_ce_naive_sum(int batch, const float* row_loss, float* loss) {

  float acc = 0;
  for (int j = 0; j < batch; j ++)acc += row_loss[j];
  loss[0] = acc;
  loss[0] /= batch;
}
