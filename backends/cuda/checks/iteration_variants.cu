// Kernel variants that probe the iteration path or break its contract on purpose, for the harness's tests of that
// path (tests/test_runner_iterations.py). backends/cuda/CMakeLists.txt builds a copy of bk_cuda with this file in
// place of the per-op files (bk_cuda_iteration_checks). None of them computes anything of its op.
#include "device.h"
#include "op.h"

static __global__ void empty_kernel() {}

// The device's global nanosecond timer (PTX %globaltimer).
static __device__ unsigned long long global_ns() {
  unsigned long long ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  return ns;
}

static __global__ void busy_kernel(unsigned long long ns) {
  const unsigned long long start = global_ns();
  while (global_ns() - start < ns) {
  }
}

// Writes no output: an output that is not in place keeps the runner's poison (NaN), an in-place one its restored
// input, so the comparison must reject both.
static bk::Status write_nothing(bk::cuda::OpCtx&) { return bk::Status::Ok; }
BK_REGISTER_CUDA(op00_saxpy, write_nothing, {.launch = write_nothing}, {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, write_nothing, {.launch = write_nothing}, {.precision = "fp32", .deterministic = true});

// "Not implemented" from launch, and from prepare: exit 2 with the sentinel, like a stub.
static bk::Status not_implemented(bk::cuda::OpCtx&) { return bk::Status::NotImplemented; }
BK_REGISTER_CUDA(op01_relu_fwd, launch_not_implemented, {.launch = not_implemented},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, prepare_not_implemented, {.prepare = not_implemented, .launch = write_nothing},
                 {.precision = "fp32", .deterministic = true});

// A launch that the device refuses: more threads per block than CUDA allows (1024), which cudaGetLastError reports.
static bk::Status too_many_threads(bk::cuda::OpCtx& c) {
  empty_kernel<<<1, 2048, 0, c.stream()>>>();
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, too_many_threads, {.launch = too_many_threads},
                 {.precision = "fp32", .deterministic = true});

// A launch that keeps the device busy for 2 ms by its own clock and writes nothing: the device time of every
// iteration is at least that when the timer events enclose the launch.
static bk::Status spin_2ms(bk::cuda::OpCtx& c) {
  busy_kernel<<<1, 1, 0, c.stream()>>>(2'000'000);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, spin_2ms, {.launch = spin_2ms}, {.precision = "fp32", .deterministic = true});

// The timed interval from above. empty_launch launches an empty kernel, so that its device time is the interval's
// own cost; copy_once copies the in-place tensor once and fill_once fills the output that is not in place once with
// 0xFF bytes, each inside the launch: the work of one restore and of one poison, which the reset does outside the
// interval. On a large tensor the empty interval must be a small fraction of either.
static bk::Status empty_launch(bk::cuda::OpCtx& c) {
  empty_kernel<<<1, 1, 0, c.stream()>>>();
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, empty_launch, {.launch = empty_launch}, {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, empty_launch, {.launch = empty_launch}, {.precision = "fp32", .deterministic = true});

static bk::Status scratch_like_y(bk::cuda::OpCtx& c) {
  c.alloc("copy", c.out("y").bytes());
  return bk::Status::Ok;
}
static bk::Status copy_y_once(bk::cuda::OpCtx& c) {
  bk::cuda::Tensor& y = c.out("y");
  bk::cuda::check(cudaMemcpyAsync(c.alloc("copy", y.bytes()), y.f32(), y.bytes(), cudaMemcpyDeviceToDevice, c.stream()),
                  "cudaMemcpyAsync");
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, copy_once, {.prepare = scratch_like_y, .launch = copy_y_once},
                 {.precision = "fp32", .deterministic = true});

static bk::Status fill_out_once(bk::cuda::OpCtx& c) {
  bk::cuda::Tensor& out = c.out("out");
  bk::cuda::check(cudaMemsetAsync(out.f32(), 0xFF, out.bytes(), c.stream()), "cudaMemsetAsync");
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, fill_once, {.launch = fill_out_once}, {.precision = "fp32", .deterministic = true});

// Writes into every element of its output how many times launch has been called in this run (this process), so
// that the output of a run is that of its last iteration exactly when it holds --warmup + --iters.
static int launches = 0;
static __global__ void fill_kernel(float* out, int n, float value) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = value;
}
static bk::Status count_launches(bk::cuda::OpCtx& c) {
  ++launches;
  const int n = static_cast<int>(c.out("out").numel());
  fill_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(c.out("out").f32(), n, static_cast<float>(launches));
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, count_launches, {.launch = count_launches},
                 {.precision = "fp32", .deterministic = true});

// A scratch buffer: created in prepare and found again by name in launch (allowed); created in launch (an error).
static bk::Status alloc_scratch(bk::cuda::OpCtx& c) {
  c.alloc("scratch", 64);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, alloc_in_prepare, {.prepare = alloc_scratch, .launch = alloc_scratch},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, alloc_in_launch, {.launch = alloc_scratch},
                 {.precision = "fp32", .deterministic = true});

// A tensor the case does not have, and an input read as the other element type: errors.
static bk::Status unknown_tensor(bk::cuda::OpCtx& c) {
  c.in("no_such_tensor");
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, unknown_tensor, {.launch = unknown_tensor},
                 {.precision = "fp32", .deterministic = true});
static bk::Status wrong_type(bk::cuda::OpCtx& c) {
  c.in("x").i32();
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, wrong_type, {.launch = wrong_type}, {.precision = "fp32", .deterministic = true});
