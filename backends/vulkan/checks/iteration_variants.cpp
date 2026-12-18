// Kernel variants that probe the iteration path or break its contract on purpose, for the harness's tests of that
// path (tests/test_runner_iterations.py, tests/test_vk_runner.py). backends/vulkan/CMakeLists.txt builds a copy of
// bk_vk with this file in place of the per-op files (bk_vk_iteration_checks); their shaders are checks/glsl/*.comp,
// compiled by the same rule into a directory of their own. None of them is a kernel of a human's op (CONTEXT §1.1):
// where one must give a right output of op01_relu_fwd it copies x into out (or its absolute value), or adds it, which
// is that op's result only on the cases the tests write for it, whose x has no negative element; the ones that compute
// op00_saxpy compute the harness's own op (CONTEXT §5).
//
// The variants carry the names of backends/cuda/checks/iteration_variants.cu where their meaning carries over. A
// Vulkan host file has one function, run, called once in the priming run and then once per iteration, so a variant
// that counts its launches counts its calls minus the priming run's. Without a Vulkan meaning: wrong_type (a tensor's
// element type reaches a shader through no typed access), and a prepare apart from the op body (skip-op leaves the
// priming run out with the body); prepare_not_implemented and unknown_tensor_in_prepare are the priming run's.
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "op.h"

namespace {

const bk::vk::ShaderDirectory kCheckShaders{BK_VK_CHECK_SHADER_DIR};

using bk::Status;
using bk::vk::Cmd;
using bk::vk::OpCtx;

constexpr uint32_t kGroup = 256;  // the workgroup size of the check shaders that take one

uint32_t elements(const bk::vk::Tensor& tensor) { return static_cast<uint32_t>(tensor.numel()); }

// One command buffer, recorded by record, submitted and waited for.
template <typename Record>
void submit_one(OpCtx& c, Record record) {
  Cmd& cmd = c.begin();
  record(cmd);
  c.wait(c.submit(cmd));
}

// The calls of run in this process: the priming run is call 1, so launch k (warm-up launches counted, as the driver
// counts them) is call k + 1.
int calls = 0;
int launch() { return ++calls - 1; }

// Writes no output: an output that is not in place keeps the runner's poison (NaN), an in-place one its restored
// input, so the comparison must reject both.
Status write_nothing(OpCtx&) { return Status::Ok; }

// "Not implemented" from every call, and from the priming run alone: exit 2 with the sentinel, like a stub.
Status not_implemented(OpCtx&) { return Status::NotImplemented; }
Status priming_not_implemented(OpCtx&) { return launch() == 0 ? Status::NotImplemented : Status::Ok; }

// A dispatch the device does not allow: a workgroup of 2048 invocations (the device allows 1024), refused when the
// pipeline is created (the Vulkan counterpart of a CUDA launch with too many threads).
Status too_many_threads(OpCtx& c) {
  c.pipeline("check_saxpy", {.bindings = 2, .push_bytes = 24, .spec = {{0, 2048u}}});
  return Status::Ok;
}

// Keeps the device busy for ns nanoseconds by its own clock, in cmd.
void spin(OpCtx& c, Cmd& cmd, uint32_t ns) {
  const auto& pipe = c.pipeline("check_spin", {.push_bytes = 4});
  cmd.bind(pipe, c.descriptor_set("spin", pipe, {}));
  cmd.push(pipe, ns);
  cmd.dispatch(1, 1, 1);
}

// A launch that keeps the device busy for 2 ms and writes nothing: its device time is at least that.
Status spin_2ms(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) { spin(c, cmd, 2'000'000); });
  return Status::Ok;
}

// 20 ms of device work in one submission: a submission long enough to show what the host does while it waits.
Status spin_20ms(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) { spin(c, cmd, 20'000'000); });
  return Status::Ok;
}

// Two dispatches of 1 ms and 2 ms in one command buffer, with a barrier between them so that they run one after the
// other: the device time is at least their sum.
Status spin_1ms_then_2ms(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) {
    spin(c, cmd, 1'000'000);
    cmd.barrier();
    spin(c, cmd, 2'000'000);
  });
  return Status::Ok;
}

// The same in two submissions, the second begun once the first is waited for: the device time is the sum of the
// two submissions' intervals, at least 3 ms, and the time between them is not in it.
Status spin_in_two_submissions(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) { spin(c, cmd, 1'000'000); });
  submit_one(c, [&](Cmd& cmd) { spin(c, cmd, 2'000'000); });
  return Status::Ok;
}

// The timed interval from above: an empty dispatch, its interval's own cost; copy_once copies the in-place tensor
// once and fill_once fills the output that is not in place once with 0xFF bytes, each inside the run: the work of
// one restore and of one poison, which the reset does outside the interval.
Status empty_launch(OpCtx& c) {
  const auto& pipe = c.pipeline("check_empty", {});
  const auto& set = c.descriptor_set("empty", pipe, {});
  submit_one(c, [&](Cmd& cmd) {
    cmd.bind(pipe, set);
    cmd.dispatch(1, 1, 1);
  });
  return Status::Ok;
}

Status copy_y_once(OpCtx& c) {
  bk::vk::Tensor& y = c.out("y");
  const bk::vk::Tensor& copy = c.alloc("copy", y.bytes());
  submit_one(c, [&](Cmd& cmd) { cmd.copy(y.range(), copy.range()); });
  return Status::Ok;
}

Status fill_out_once(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) { cmd.fill(c.out("out").range(), 0xFFFFFFFFu); });
  return Status::Ok;
}

// Writes into every element of its output the number of its launch. Registered deterministic, the run fails on the
// second launch; registered nondeterministic, the output of a run is that of its last launch exactly when it holds
// --warmup + --iters, and its minimum and maximum over the launches are 1 and --warmup + --iters.
Status count_launches(OpCtx& c) {
  const auto value = static_cast<float>(launch());
  submit_one(c, [&](Cmd& cmd) { cmd.fill(c.out("out").range(), std::bit_cast<uint32_t>(value)); });
  return Status::Ok;
}

// Outputs whose bits change between launches while their values compare equal, or are NaN both times.
template <uint32_t kFirst, uint32_t kLater>
Status bits_change(OpCtx& c) {
  const uint32_t bits = launch() == 1 ? kFirst : kLater;
  submit_one(c, [&](Cmd& cmd) { cmd.fill(c.out("out").range(), bits); });
  return Status::Ok;
}

// Several outputs (op01_adam: p, m and v, all in place), each left as the restore made it, except that launch 2 adds
// 1 to the first element of v (the last output) or of m (the second).
template <bool kV>
Status add_one_in_launch_2(OpCtx& c) {
  const auto& pipe = c.pipeline("check_add_one", {.bindings = 1});
  const auto& set = c.descriptor_set("changed", pipe, {c.out(kV ? "v" : "m")});
  if (launch() == 2) {
    submit_one(c, [&](Cmd& cmd) {
      cmd.bind(pipe, set);
      cmd.dispatch(1, 1, 1);
    });
  }
  return Status::Ok;
}

// A scratch buffer: created in the priming run and found again by name later (allowed); created after it (an
// error).
Status alloc_every_run(OpCtx& c) {
  c.alloc("scratch", 64);
  return Status::Ok;
}
Status alloc_after_priming(OpCtx& c) {
  if (launch() > 0) c.alloc("scratch", 64);
  return Status::Ok;
}

// A tensor the case does not have, in every run (the priming run's is the first), or in the priming run alone.
Status unknown_tensor(OpCtx& c) {
  c.in("no_such_tensor");
  return Status::Ok;
}
Status unknown_tensor_in_priming(OpCtx& c) {
  if (launch() == 0) c.in("no_such_tensor");
  return Status::Ok;
}

// --- op00_saxpy, fused or not, a wrong element in launch 2 (nondeterministic registrations) -------------------------

struct SaxpyPush {
  uint32_t n;
  float a;
  uint32_t fused;
  int32_t bad;
  float offset;
  uint32_t bounded;
};

void saxpy(OpCtx& c, bool fused, int32_t bad, float offset, bool bounded = true) {
  const bk::vk::Tensor& x = c.in("x");
  const auto& pipe = c.pipeline("check_saxpy", {.bindings = 2, .push_bytes = 24, .spec = {{0, kGroup}}});
  const auto& set = c.descriptor_set("xy", pipe, {x, c.out("y")});
  const SaxpyPush push{elements(x), c.param_f32("a"), fused ? 1u : 0u, bad, offset, bounded ? 1u : 0u};
  submit_one(c, [&](Cmd& cmd) {
    cmd.bind(pipe, set);
    cmd.push(pipe, push);
    cmd.dispatch(bk::div_up(push.n, pipe.spec_u32(0)), 1, 1);
  });
}

// Fused in odd launches, two roundings in even ones: outputs that differ between launches within the tolerance.
Status nondet_within_bound(OpCtx& c) {
  saxpy(c, launch() % 2 == 1, -1, 0);
  return Status::Ok;
}

// Correct (fused) in every launch but the second, which leaves the middle element of y 1 off or NaN.
template <bool kNan>
Status wrong_in_launch_2(OpCtx& c) {
  const auto middle = static_cast<int32_t>(c.in("x").numel() / 2);
  saxpy(c, true, launch() == 2 ? middle : -1, kNan ? std::numeric_limits<float>::quiet_NaN() : 1.0f);
  return Status::Ok;
}

// op00_saxpy without the bound check: every invocation of the dispatch rounded up to whole workgroups of 256
// computes, so a size that is not a multiple of 256 reads x and y past their end and writes y there.
Status no_bound_check(OpCtx& c) {
  launch();
  saxpy(c, false, -1, 0, false);
  return Status::Ok;
}

// --- out-of-range accesses (the guard regions, run_buffers.h) -------------------------------------------------------

struct CopyPush {
  uint32_t n;
  uint32_t at;
  int32_t from;
};

// out = x bit for bit for n elements, except out[at] = x[from].
void record_copy(OpCtx& c, Cmd& cmd, uint32_t n, uint32_t at = ~0u, int32_t from = 0) {
  const auto& pipe = c.pipeline("check_copy", {.bindings = 2, .push_bytes = 12});
  cmd.bind(pipe, c.descriptor_set("copy", pipe, {c.in("x"), c.out("out")}));
  cmd.push(pipe, CopyPush{n, at, from});
  cmd.dispatch(bk::div_up(n, kGroup), 1, 1);
}

// target[first + k] = 0 for k < count, after a barrier from the dispatches before.
void record_write(OpCtx& c, Cmd& cmd, const char* set_name, const bk::vk::Tensor& target, int32_t first,
                  uint32_t count) {
  const auto& pipe = c.pipeline("check_write", {.bindings = 1, .push_bytes = 8});
  const auto& set = c.descriptor_set(set_name, pipe, {target});
  cmd.barrier();
  cmd.bind(pipe, set);
  const struct {
    int32_t first;
    uint32_t count;
  } push{first, count};
  cmd.push(pipe, push);
  cmd.dispatch(bk::div_up(count, kGroup), 1, 1);
}

// out = x, element by element (op01_relu_fwd's result where x has no negative element): the control.
Status copy_x(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) { record_copy(c, cmd, elements(c.in("x"))); });
  return Status::Ok;
}

// --- Stores into an input (the check of the inputs after the last launch, bk/driver.h) ------------------------------

// out = |x| (op01_relu_fwd's result where x has no negative element, as copy_x's), and by store a store into the
// input x: 1 x[0] = -|x[0]|, 2 x[0] = |x[0]| (the value back on those cases); check_abs_store. A launch reads x[0] as
// |x[0]|, so the store changes no output, and a variant registered deterministic gives the same output in every
// launch: the check of the inputs alone sees the store.
void record_abs_store(OpCtx& c, Cmd& cmd, uint32_t store) {
  const auto& pipe = c.pipeline("check_abs_store", {.bindings = 2, .push_bytes = 8});
  cmd.bind(pipe, c.descriptor_set("abs", pipe, {c.in("x"), c.out("out")}));
  const struct {
    uint32_t n;
    uint32_t store;
  } push{elements(c.in("x")), store};
  cmd.push(pipe, push);
  cmd.dispatch(bk::div_up(push.n, kGroup), 1, 1);
}

// kWhen: 0 never (the control), 1 every run, the priming run included, 2 launch 2 alone, 3 launch 2 and the value
// back in launch 3 (the bytes of x at the end are those uploaded: not detected, since the check compares the state
// after the last launch), 4 the priming run alone (bk_cuda's prepare; --selftest skip-op leaves it out here).
template <int kWhen>
Status input_store(OpCtx& c) {
  const int run = launch();
  uint32_t store = 0;
  if (kWhen == 1 || ((kWhen == 2 || kWhen == 3) && run == 2) || (kWhen == 4 && run == 0)) store = 1;
  if (kWhen == 3 && run == 3) store = 2;
  submit_one(c, [&](Cmd& cmd) { record_abs_store(c, cmd, store); });
  return Status::Ok;
}

// op01_adam (p, g, m, v in; p, m, v in place): 1 added to the first element of g, an input that is not in place, in
// every run (the check of the inputs names g, the second input); or of p, m and v, written on purpose, which the
// check leaves to the comparison of the outputs. Each launch leaves the outputs as the restore made them otherwise.
Status add_one_to(OpCtx& c, std::initializer_list<const char*> names, bool input) {
  const auto& pipe = c.pipeline("check_add_one", {.bindings = 1});
  submit_one(c, [&](Cmd& cmd) {
    for (const char* name : names) {
      cmd.bind(pipe, c.descriptor_set(name, pipe, {input ? c.in(name) : c.out(name)}));
      cmd.dispatch(1, 1, 1);
    }
  });
  return Status::Ok;
}
Status add_one_to_g(OpCtx& c) { return add_one_to(c, {"g"}, true); }

// op02_softmax_ce: 7 stored into t[0], its int32 labels, an input that is not in place, in every run; the outputs
// keep the poison (the run ends at the check of the inputs, before any comparison).
Status store_into_t(OpCtx& c) {
  bk::vk::BufferRange first = c.in("t").range();
  first.bytes = 4;
  submit_one(c, [&](Cmd& cmd) { cmd.fill(first, 7u); });
  return Status::Ok;
}
Status add_one_in_place(OpCtx& c) { return add_one_to(c, {"p", "m", "v"}, false); }

// The control's output, and kCount elements written kAfter elements after the end of out.
template <int32_t kAfter, uint32_t kCount>
Status copy_and_write_after_end(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) {
    record_copy(c, cmd, elements(c.in("x")));
    record_write(c, cmd, "out", c.out("out"), static_cast<int32_t>(elements(c.out("out"))) + kAfter, kCount);
  });
  return Status::Ok;
}

// The control's output, and one element written just after the end of the input x, or of a scratch buffer of 16
// elements.
Status write_after_input(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) {
    record_copy(c, cmd, elements(c.in("x")));
    record_write(c, cmd, "x", c.in("x"), static_cast<int32_t>(elements(c.in("x"))), 1);
  });
  return Status::Ok;
}
Status write_after_scratch(OpCtx& c) {
  const bk::vk::Tensor& scratch = c.alloc("scratch", 16 * sizeof(float));
  submit_one(c, [&](Cmd& cmd) {
    record_copy(c, cmd, elements(c.in("x")));
    record_write(c, cmd, "scratch", scratch, 16, 1);
  });
  return Status::Ok;
}

// The copy one element too far, out[n] = x[n]: the first element of x's guard copied over the first of out's. Each
// buffer has a marker of its own, so out's guard changes although the value written is a guard's.
Status copy_one_past_end(OpCtx& c) {
  submit_one(c, [&](Cmd& cmd) { record_copy(c, cmd, elements(c.in("x")) + 1); });
  return Status::Ok;
}

// The control's output, but one element read one past the end: out[n - 1] = x[n]. The guard is NaN, so the output is
// not finite there.
Status read_after_end(OpCtx& c) {
  const uint32_t n = elements(c.in("x"));
  submit_one(c, [&](Cmd& cmd) { record_copy(c, cmd, n, n - 1, static_cast<int32_t>(n)); });
  return Status::Ok;
}

// --- several operations in one run, all timed (op.h, "What is timed") -----------------------------------------------

// out += x after out = 0, a fill and a barrier before the dispatch in one command buffer (the control's output);
// without the fill out starts as the runner's poison, NaN, and stays NaN.
template <bool kZeroFill>
Status accumulate(OpCtx& c) {
  bk::vk::Tensor& out = c.out("out");
  const auto& pipe = c.pipeline("check_accumulate", {.bindings = 2, .push_bytes = 4});
  const auto& set = c.descriptor_set("accumulate", pipe, {c.in("x"), out});
  submit_one(c, [&](Cmd& cmd) {
    if (kZeroFill) {
      cmd.fill(out.range(), 0);
      cmd.barrier(::vk::PipelineStageFlagBits::eTransfer, ::vk::AccessFlagBits::eTransferWrite,
                  ::vk::PipelineStageFlagBits::eComputeShader,
                  ::vk::AccessFlagBits::eShaderRead | ::vk::AccessFlagBits::eShaderWrite);
    }
    cmd.bind(pipe, set);
    cmd.push(pipe, elements(out));
    cmd.dispatch(bk::div_up(elements(out), kGroup), 1, 1);
  });
  return Status::Ok;
}

// op00_saxpy in two dispatches, the shape of a two-pass reduction: the first writes a * x into a scratch buffer, the
// second reads it and adds it to y, a barrier between them.
Status two_pass(OpCtx& c) {
  const bk::vk::Tensor& x = c.in("x");
  const bk::vk::Tensor& ax = c.alloc("ax", x.bytes());
  const auto& scale = c.pipeline("check_scale", {.bindings = 2, .push_bytes = 8});
  const auto& add = c.pipeline("check_add", {.bindings = 2, .push_bytes = 4});
  const auto& scale_set = c.descriptor_set("scale", scale, {x, ax});
  const auto& add_set = c.descriptor_set("add", add, {ax, c.out("y")});
  const uint32_t n = elements(x);
  const struct {
    uint32_t n;
    float a;
  } push{n, c.param_f32("a")};
  submit_one(c, [&](Cmd& cmd) {
    cmd.bind(scale, scale_set);
    cmd.push(scale, push);
    cmd.dispatch(bk::div_up(n, kGroup), 1, 1);
    cmd.barrier();
    cmd.bind(add, add_set);
    cmd.push(add, n);
    cmd.dispatch(bk::div_up(n, kGroup), 1, 1);
  });
  return Status::Ok;
}

// The same two dispatches without the barrier between them: the second reads what the first writes, a
// read-after-write hazard, which validation (BK_VK_VALIDATION=1) must report and which ends the run with exit 1.
// Without validation nothing reports it; the result can then differ between launches, so it is registered
// nondeterministic, and the tests do not judge its output.
Status two_pass_without_barrier(OpCtx& c) {
  const bk::vk::Tensor& x = c.in("x");
  const bk::vk::Tensor& ax = c.alloc("ax", x.bytes());
  const auto& scale = c.pipeline("check_scale", {.bindings = 2, .push_bytes = 8});
  const auto& add = c.pipeline("check_add", {.bindings = 2, .push_bytes = 4});
  const auto& scale_set = c.descriptor_set("scale", scale, {x, ax});
  const auto& add_set = c.descriptor_set("add", add, {ax, c.out("y")});
  const uint32_t n = elements(x);
  const struct {
    uint32_t n;
    float a;
  } push{n, c.param_f32("a")};
  submit_one(c, [&](Cmd& cmd) {
    cmd.bind(scale, scale_set);
    cmd.push(scale, push);
    cmd.dispatch(bk::div_up(n, kGroup), 1, 1);
    cmd.bind(add, add_set);
    cmd.push(add, n);
    cmd.dispatch(bk::div_up(n, kGroup), 1, 1);
  });
  return Status::Ok;
}

// --- the rules of a run (op.h, "The rules") --------------------------------------------------------------------------

// A submission not waited for, and a command buffer begun and not submitted, when run returns: exit 1.
Status submission_not_waited_for(OpCtx& c) {
  Cmd& cmd = c.begin();
  cmd.fill(c.out("out").range(), 0);
  c.submit(cmd);
  return Status::Ok;
}
Status command_buffer_not_submitted(OpCtx& c) {
  c.begin().fill(c.out("out").range(), 0);
  return Status::Ok;
}

// 64 submissions, the most a run may time, each a fill of out with 0: allowed; one more: exit 1.
template <int kSubmissions>
Status submissions(OpCtx& c) {
  for (int i = 0; i < kSubmissions; ++i) submit_one(c, [&](Cmd& cmd) { cmd.fill(c.out("out").range(), 0); });
  return Status::Ok;
}

// The four types of specialisation constants (check_spec_types.comp: ids 1 int, 2 uint, 3 float, 4 bool), each set
// by --spec or left at the shader's default, written into out[0..3].
Status spec_types(OpCtx& c) {
  const auto& pipe = c.pipeline("check_spec_types", {.bindings = 1});
  const auto& set = c.descriptor_set("out", pipe, {c.out("out")});
  submit_one(c, [&](Cmd& cmd) {
    cmd.bind(pipe, set);
    cmd.dispatch(1, 1, 1);
  });
  return Status::Ok;
}

}  // namespace

BK_REGISTER_VK(op00_saxpy, write_nothing, write_nothing, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, write_nothing, write_nothing, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, launch_not_implemented, not_implemented, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, prepare_not_implemented, priming_not_implemented,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, too_many_threads, too_many_threads, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, spin_2ms, spin_2ms, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, spin_20ms, spin_20ms, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, spin_1ms_then_2ms, spin_1ms_then_2ms, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, spin_in_two_submissions, spin_in_two_submissions,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op00_saxpy, empty_launch, empty_launch, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, empty_launch, empty_launch, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, empty_launch_nondet, empty_launch, {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op00_saxpy, copy_once, copy_y_once, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, fill_once, fill_out_once, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, count_launches, count_launches, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, count_launches_nondet, count_launches, {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op01_relu_fwd, negative_zero_in_launch_2, (bits_change<0x00000000u, 0x80000000u>),
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, nan_payload_in_launch_2, (bits_change<0x7fc00000u, 0x7fc00001u>),
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_adam, last_output_differs_in_launch_2, add_one_in_launch_2<true>,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_adam, second_output_off_in_launch_2, add_one_in_launch_2<false>,
               {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op01_relu_fwd, alloc_in_prepare, alloc_every_run, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, alloc_in_launch, alloc_after_priming, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, unknown_tensor, unknown_tensor, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, unknown_tensor_in_prepare, unknown_tensor_in_priming,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op00_saxpy, nondet_within_bound, nondet_within_bound, {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op00_saxpy, nondet_off_in_launch_2, wrong_in_launch_2<false>,
               {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op00_saxpy, nondet_nan_in_launch_2, wrong_in_launch_2<true>,
               {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op00_saxpy, no_bound_check, no_bound_check, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, copy_x, copy_x, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, input_store_none, input_store<0>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, input_store_every_launch, input_store<1>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, input_store_in_launch_2, input_store<2>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, input_store_and_back, input_store<3>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, input_store_in_prepare, input_store<4>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_adam, input_store_into_g, add_one_to_g, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op02_softmax_ce, input_store_into_t, store_into_t, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_adam, add_one_in_place_every_launch, add_one_in_place,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, write_after_end_1, (copy_and_write_after_end<0, 1>),
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, write_after_end_block, (copy_and_write_after_end<0, 256>),
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, write_100_after_end, (copy_and_write_after_end<100, 1>),
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, write_after_input, write_after_input, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, write_after_scratch, write_after_scratch, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, copy_one_past_end, copy_one_past_end, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, read_after_end, read_after_end, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, zero_fill_then_accumulate, accumulate<true>,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, accumulate_without_zero_fill, accumulate<false>,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op00_saxpy, two_pass, two_pass, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op00_saxpy, two_pass_without_barrier, two_pass_without_barrier,
               {.precision = "fp32", .deterministic = false});
BK_REGISTER_VK(op01_relu_fwd, submission_not_waited_for, submission_not_waited_for,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, command_buffer_not_submitted, command_buffer_not_submitted,
               {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, submissions_64, submissions<64>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, submissions_65, submissions<65>, {.precision = "fp32", .deterministic = true});
BK_REGISTER_VK(op01_relu_fwd, spec_types, spec_types, {.precision = "fp32", .deterministic = true});
