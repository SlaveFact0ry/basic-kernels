// Kernel variants that probe the iteration path or break its contract on purpose, for the harness's tests of that
// path (tests/test_runner_iterations.py). backends/cuda/CMakeLists.txt builds a copy of bk_cuda with this file in
// place of the per-op files (bk_cuda_iteration_checks). None of them is a kernel of a human's op (CONTEXT §1.1):
// where one must give a right output of op01_relu_fwd it copies x into out (or its absolute value), or adds it, which
// is that op's result only on the cases the tests write for it, whose x has no negative element; the ones that compute
// op00_saxpy compute the harness's own op (CONTEXT §5).
#include <limits>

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
BK_REGISTER_CUDA(op01_relu_fwd, empty_launch_nondet, {.launch = empty_launch},
                 {.precision = "fp32", .deterministic = false});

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

// Writes into every element of its output how many times launch has been called in this run (this process). Its
// output changes from launch to launch: registered deterministic, the run fails on the second launch; registered
// nondeterministic, the output of a run is that of its last launch exactly when it holds --warmup + --iters, and its
// minimum and maximum over the launches are 1 and --warmup + --iters exactly when every launch counts.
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
BK_REGISTER_CUDA(op01_relu_fwd, count_launches_nondet, {.launch = count_launches},
                 {.precision = "fp32", .deterministic = false});

// Outputs whose bits change between launches while their values compare equal, or are NaN both times: out filled
// with +0.0 in launch 1 and -0.0 from launch 2 on, or with the NaN 0x7fc00000 and then the NaN 0x7fc00001.
// Registered deterministic, the run must end on launch 2, since the outputs are compared bit for bit.
static __global__ void fill_bits_kernel(float* out, int n, unsigned bits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __uint_as_float(bits);
}
template <unsigned kFirst, unsigned kLater>
static bk::Status bits_change(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.out("out").numel());
  fill_bits_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(c.out("out").f32(), n,
                                                               ++launches == 1 ? kFirst : kLater);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, negative_zero_in_launch_2, {.launch = bits_change<0x00000000u, 0x80000000u>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, nan_payload_in_launch_2, {.launch = bits_change<0x7fc00000u, 0x7fc00001u>},
                 {.precision = "fp32", .deterministic = true});

// Several outputs (op01_adam: p, m and v, all in place): each launch leaves them as the restore made them, their
// inputs, except that launch 2 adds 1 to the first element of one of them: v, the last output of the manifest
// (registered deterministic, the run must end on launch 2 naming v), or m, the second (registered
// nondeterministic, m's maximum over the launches holds the change while the last launch's outputs are the inputs).
static __global__ void add_one_kernel(float* element) { *element += 1.0f; }
static int adam_launches = 0;
static bk::Status change_v_in_launch_2(bk::cuda::OpCtx& c) {
  if (++adam_launches == 2) add_one_kernel<<<1, 1, 0, c.stream()>>>(c.out("v").f32());
  return bk::Status::Ok;
}
static bk::Status change_m_in_launch_2(bk::cuda::OpCtx& c) {
  if (++adam_launches == 2) add_one_kernel<<<1, 1, 0, c.stream()>>>(c.out("m").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_adam, last_output_differs_in_launch_2, {.launch = change_v_in_launch_2},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_adam, second_output_off_in_launch_2, {.launch = change_m_in_launch_2},
                 {.precision = "fp32", .deterministic = false});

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

// An error in prepare: a tensor the case does not have.
BK_REGISTER_CUDA(op01_relu_fwd, unknown_tensor_in_prepare, {.prepare = unknown_tensor, .launch = write_nothing},
                 {.precision = "fp32", .deterministic = true});

// --- Nondeterministic registrations (op00_saxpy, y in place) --------------------------------------------------------

// y = a * x + y, fused (one rounding) or not (two roundings, as NumPy computes the fp32 expected output); both are
// within op00_saxpy's tolerance. Then, when bad >= 0, y[bad] plus offset: 1 is far out of the tolerance, NaN is not
// finite.
static __global__ void saxpy_kernel(int n, float a, const float* x, float* y, bool fused, int bad, float offset) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float result = fused ? __fmaf_rn(a, x[i], y[i]) : __fadd_rn(__fmul_rn(a, x[i]), y[i]);
  y[i] = i == bad ? result + offset : result;
}
static int saxpy_launches = 0;
static void saxpy(bk::cuda::OpCtx& c, bool fused, int bad, float offset) {
  const int n = static_cast<int>(c.in("x").numel());
  saxpy_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, c.param_f32("a"), c.in("x").f32(), c.out("y").f32(),
                                                           fused, bad, offset);
}

// Fused in odd launches, two roundings in even ones: outputs that differ between launches within the tolerance.
static bk::Status nondet_within_bound(bk::cuda::OpCtx& c) {
  saxpy(c, ++saxpy_launches % 2 == 1, -1, 0);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, nondet_within_bound, {.launch = nondet_within_bound},
                 {.precision = "fp32", .deterministic = false});

// Correct (fused) in every launch but the second, which leaves the middle element of y 1 off or NaN: the last
// launch's output passes, its maximum (off) or both its minimum and maximum (NaN) over the launches do not.
static bk::Status off_in_launch_2(bk::cuda::OpCtx& c) {
  const int middle = static_cast<int>(c.in("x").numel() / 2);
  saxpy(c, true, ++saxpy_launches == 2 ? middle : -1, 1.0f);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, nondet_off_in_launch_2, {.launch = off_in_launch_2},
                 {.precision = "fp32", .deterministic = false});
static bk::Status nan_in_launch_2(bk::cuda::OpCtx& c) {
  const int middle = static_cast<int>(c.in("x").numel() / 2);
  saxpy(c, true, ++saxpy_launches == 2 ? middle : -1, std::numeric_limits<float>::quiet_NaN());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, nondet_nan_in_launch_2, {.launch = nan_in_launch_2},
                 {.precision = "fp32", .deterministic = false});

// --- Stores into an input (the check of the inputs after the last launch, bk/driver.h) ------------------------------

// out = |x| element by element (op01_relu_fwd's result where x has no negative element, as copy_x's), and, by
// store, a store into the input x through its read-only address: 1 x[0] = -|x[0]|, 2 x[0] = |x[0]| (the value back
// on those cases). A launch reads x[0] as |x[0]|, so the store changes no output, and a variant registered
// deterministic gives the same output in every launch: the check of the inputs alone sees the store.
static __global__ void abs_storing_kernel(int n, float* x, float* out, int store) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float value = x[i];
  out[i] = fabsf(value);
  if (i == 0 && store == 1) x[0] = -fabsf(value);
  if (i == 0 && store == 2) x[0] = fabsf(value);
}
static __global__ void negate_first_kernel(float* x) { x[0] = -fabsf(x[0]); }
// The store into a read-only input: the address of c.in("x") made writable.
static float* writable_x(bk::cuda::OpCtx& c) { return const_cast<float*>(c.in("x").f32()); }
static int store_launches = 0;
// kWhen: 0 never (the control), 1 every launch, 2 launch 2 alone, 3 launch 2 and the value back in launch 3 (the
// bytes of x at the end are those uploaded: not detected, since the check compares the state after the last launch).
template <int kWhen>
static bk::Status input_store(bk::cuda::OpCtx& c) {
  const int launch = ++store_launches;
  int store = 0;
  if (kWhen == 1 || (kWhen >= 2 && launch == 2)) store = 1;
  if (kWhen == 3 && launch == 3) store = 2;
  const int n = static_cast<int>(c.in("x").numel());
  abs_storing_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, writable_x(c), c.out("out").f32(), store);
  return bk::Status::Ok;
}
// The store in prepare alone: --selftest skip-op still runs prepare, so its run is checked after the last reset.
static bk::Status negate_first_in_prepare(bk::cuda::OpCtx& c) {
  negate_first_kernel<<<1, 1, 0, c.stream()>>>(writable_x(c));
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, input_store_none, {.launch = input_store<0>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, input_store_every_launch, {.launch = input_store<1>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, input_store_in_launch_2, {.launch = input_store<2>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, input_store_and_back, {.launch = input_store<3>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, input_store_in_prepare, {.prepare = negate_first_in_prepare, .launch = input_store<0>},
                 {.precision = "fp32", .deterministic = true});

// op01_adam (p, g, m, v in; p, m, v in place): 1 added to the first element of g, an input that is not in place, in
// every launch (the check of the inputs names g, the second input); or of p, m and v, written on purpose, which the
// check leaves to the comparison of the outputs. Each launch leaves the outputs as the restore made them otherwise.
static bk::Status add_one_to_g(bk::cuda::OpCtx& c) {
  add_one_kernel<<<1, 1, 0, c.stream()>>>(const_cast<float*>(c.in("g").f32()));
  return bk::Status::Ok;
}
static bk::Status add_one_in_place(bk::cuda::OpCtx& c) {
  for (const char* name : {"p", "m", "v"}) add_one_kernel<<<1, 1, 0, c.stream()>>>(c.out(name).f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_adam, input_store_into_g, {.launch = add_one_to_g}, {.precision = "fp32", .deterministic = true});

// op02_softmax_ce: 7 stored into t[0], its int32 labels, an input that is not in place, in every launch; the outputs
// keep the poison (the run ends at the check of the inputs, before any comparison).
static __global__ void store_seven(int32_t* element) { *element = 7; }
static bk::Status store_into_t(bk::cuda::OpCtx& c) {
  store_seven<<<1, 1, 0, c.stream()>>>(const_cast<int32_t*>(c.in("t").i32()));
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op02_softmax_ce, input_store_into_t, {.launch = store_into_t},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_adam, add_one_in_place_every_launch, {.launch = add_one_in_place},
                 {.precision = "fp32", .deterministic = true});

// --- Out-of-range accesses (the guard regions, bk/guard.h) ---------------------------------------------------------

// out = x, element by element (op01_relu_fwd's result where x has no negative element): the control.
static __global__ void copy_kernel(int n, const float* x, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = x[i];
}
static void copy_x(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel());
  copy_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, c.in("x").f32(), c.out("out").f32());
}
static bk::Status copy_only(bk::cuda::OpCtx& c) {
  copy_x(c);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, copy_x, {.launch = copy_only}, {.precision = "fp32", .deterministic = true});

// Writes 0 into base[first + k] for k < count: out of range for a first below 0 or at the end of the tensor.
static __global__ void write_range(float* base, long long first, int count) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) base[first + k] = 0.0f;
}
static void write_out_of_range(float* base, long long first, int count, cudaStream_t stream) {
  write_range<<<bk::div_up(count, 256), 256, 0, stream>>>(base, first, count);
}

// The control's correct output, and one element or one block of 256 elements written just after its end or just
// before its start: the guard check, not the comparison, must end the run.
template <int kFirst, int kCount>  // kFirst < 0: before the start; else that many elements after the end
static bk::Status copy_and_write(bk::cuda::OpCtx& c) {
  copy_x(c);
  bk::cuda::Tensor& out = c.out("out");
  write_out_of_range(out.f32(), kFirst < 0 ? kFirst : out.numel() + kFirst, kCount, c.stream());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, write_after_end_1, {.launch = copy_and_write<0, 1>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, write_after_end_block, {.launch = copy_and_write<0, 256>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, write_before_start_1, {.launch = copy_and_write<-1, 1>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, write_before_start_block, {.launch = copy_and_write<-256, 256>},
                 {.precision = "fp32", .deterministic = true});

// Launches beyond the requested ones (the time-based warm-up of measurement mode, common/include/bk/driver.h): copy_x's
// output in every launch before kLateLaunch and, from that launch on, 1 added to out[0] (changes_from_launch_40,
// registered deterministic: the launch's determinism check must end the run) or 0 written just after the end of out
// (guard_write_from_launch_40: the launch's guard check must). kLateLaunch is beyond the --warmup + --iters of the
// tests that run them, so only the launches that measurement mode adds reach it.
constexpr int kLateLaunch = 40;
static int late_launches = 0;
template <bool kGuard>
static bk::Status late_fault(bk::cuda::OpCtx& c) {
  copy_x(c);
  if (++late_launches < kLateLaunch) return bk::Status::Ok;
  bk::cuda::Tensor& out = c.out("out");
  if constexpr (kGuard) {
    write_out_of_range(out.f32(), out.numel(), 1, c.stream());
  } else {
    add_one_kernel<<<1, 1, 0, c.stream()>>>(out.f32());
  }
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, changes_from_launch_40, {.launch = late_fault<false>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, guard_write_from_launch_40, {.launch = late_fault<true>},
                 {.precision = "fp32", .deterministic = true});

// One element written just after the end of the input x (through a pointer cast from its read-only one), and of a
// scratch buffer of 16 elements.
static bk::Status write_after_input(bk::cuda::OpCtx& c) {
  copy_x(c);
  const bk::cuda::Tensor& x = c.in("x");
  write_out_of_range(const_cast<float*>(x.f32()), x.numel(), 1, c.stream());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, write_after_input, {.launch = write_after_input},
                 {.precision = "fp32", .deterministic = true});
constexpr int kScratch = 16;
static bk::Status alloc_16(bk::cuda::OpCtx& c) {
  c.alloc("scratch", kScratch * sizeof(float));
  return bk::Status::Ok;
}
static bk::Status write_after_scratch(bk::cuda::OpCtx& c) {
  copy_x(c);
  write_out_of_range(static_cast<float*>(c.alloc("scratch", kScratch * sizeof(float))), kScratch, 1, c.stream());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, write_after_scratch, {.prepare = alloc_16, .launch = write_after_scratch},
                 {.precision = "fp32", .deterministic = true});

// The copy one element too far, out[n] = x[n]: the first element of x's guard copied over the first of out's. Each
// buffer has a marker of its own, so out's guard changes although the value written is a guard's.
static bk::Status copy_one_past_end(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel()) + 1;
  copy_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, c.in("x").f32(), c.out("out").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, copy_one_past_end, {.launch = copy_one_past_end},
                 {.precision = "fp32", .deterministic = true});

// op00_saxpy without the bound check: the grid is rounded up to whole blocks of 256 and every thread computes, so a
// size that is not a multiple of 256 reads x and y past their end and writes y there.
static __global__ void saxpy_unbounded(float a, const float* x, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  y[i] = a * x[i] + y[i];
}
static bk::Status no_bound_check(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel());
  saxpy_unbounded<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(c.param_f32("a"), c.in("x").f32(), c.out("y").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, no_bound_check, {.launch = no_bound_check}, {.precision = "fp32", .deterministic = true});

// The control's output, but one element read out of range: out[n - 1] = x[n] (one past the end), or out[0] = x[-1]
// (one before the start). The guard is NaN, so the output is not finite there.
static __global__ void copy_shifted_kernel(int n, const float* x, float* out, int at, int from) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = x[i == at ? from : i];
}
template <bool kAfterEnd>
static bk::Status read_out_of_range(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel());
  copy_shifted_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, c.in("x").f32(), c.out("out").f32(),
                                                                  kAfterEnd ? n - 1 : 0, kAfterEnd ? n : -1);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, read_after_end, {.launch = read_out_of_range<true>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, read_before_start, {.launch = read_out_of_range<false>},
                 {.precision = "fp32", .deterministic = true});

// --- Several device operations in one launch, all timed (op.h, "What a launch may contain") ------------------------

// out += x after out = 0 with cudaMemsetAsync on the launch's stream (the control's output); without the zero-fill
// out starts as the runner's poison, NaN, and stays NaN.
static __global__ void accumulate_kernel(int n, const float* x, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] += x[i];
}
template <bool kZeroFill>
static bk::Status accumulate(bk::cuda::OpCtx& c) {
  bk::cuda::Tensor& out = c.out("out");
  const int n = static_cast<int>(out.numel());
  if (kZeroFill) bk::cuda::check(cudaMemsetAsync(out.f32(), 0, out.bytes(), c.stream()), "cudaMemsetAsync");
  accumulate_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, c.in("x").f32(), out.f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, zero_fill_then_accumulate, {.launch = accumulate<true>},
                 {.precision = "fp32", .deterministic = true});
BK_REGISTER_CUDA(op01_relu_fwd, accumulate_without_zero_fill, {.launch = accumulate<false>},
                 {.precision = "fp32", .deterministic = true});

// op00_saxpy in two kernels, the shape of a two-pass reduction: the first writes a * x into a scratch buffer, the
// second reads it and adds it to y.
static __global__ void scale_kernel(int n, float a, const float* x, float* ax) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ax[i] = a * x[i];
}
static __global__ void add_kernel(int n, const float* ax, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = ax[i] + y[i];
}
static bk::Status alloc_ax(bk::cuda::OpCtx& c) {
  c.alloc("ax", c.in("x").bytes());
  return bk::Status::Ok;
}
static bk::Status two_pass(bk::cuda::OpCtx& c) {
  const int n = static_cast<int>(c.in("x").numel());
  auto* const ax = static_cast<float*>(c.alloc("ax", c.in("x").bytes()));
  scale_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, c.param_f32("a"), c.in("x").f32(), ax);
  add_kernel<<<bk::div_up(n, 256), 256, 0, c.stream()>>>(n, ax, c.out("y").f32());
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op00_saxpy, two_pass, {.prepare = alloc_ax, .launch = two_pass},
                 {.precision = "fp32", .deterministic = true});

// Two kernels that keep the device busy for 1 ms and then 2 ms by its own clock: the device time of every launch is
// at least their sum when the timer encloses both.
static bk::Status spin_1ms_then_2ms(bk::cuda::OpCtx& c) {
  busy_kernel<<<1, 1, 0, c.stream()>>>(1'000'000);
  busy_kernel<<<1, 1, 0, c.stream()>>>(2'000'000);
  return bk::Status::Ok;
}
BK_REGISTER_CUDA(op01_relu_fwd, spin_1ms_then_2ms, {.launch = spin_1ms_then_2ms},
                 {.precision = "fp32", .deterministic = true});
