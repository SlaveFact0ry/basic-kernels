// Kernel variants that probe bk_tt's iteration path or break its contract on purpose, for the harness's tests of that
// path (tests/test_runner_iterations.py), with the names of bk_cuda's and bk_vk's
// (backends/cuda/checks/iteration_variants.cu). backends/tt/CMakeLists.txt builds a copy of the runner with this file
// in place of the per-op files (bk_tt_iteration_checks, loaded by its launcher); its kernels are in checks/device/
// (OpCtx::kernel_path). None of them is a kernel of a human's op (CONTEXT §1.1): where one must give a right output of
// op01_relu_fwd it copies x into out (or its absolute value), which is that op's result only on the cases the tests
// write for it, whose x has no negative element; the ones that compute op00_saxpy compute the harness's own op. The
// float32 path variants (fp32_*, at the end; tests/test_tt_device.py) are registered on op00_saxpy for its tensors
// and param only: they compute y = x, x + y, x * y or x * a through the SFPU, in three register setups.
//
// Every other variant is one or more programs of one data movement kernel, device/probe.cpp, on core (0, 0), which runs
// the operations its arguments list (a copy, a fill, a store at a page and position, the soft float32 arithmetic of
// op00_saxpy, a spin on the device's wall clock). A page is a 32x32 tile; a page index below 0 wraps around (uint32),
// as the address generators' does, and lands in the guard pages before the first tile (backends/tt/buffer.h). Every
// tensor is Float32 (Int32 for the labels): no derived case is needed. Variants that act in some launches only count
// the launches in a scratch buffer of their own ("launches"), which no reset touches.
//
// What has no Tenstorrent meaning is not here, and the tests skip it with the reason (NOT_ON_TT): a launch function
// that says "not implemented" or allocates (a TT host file has build alone; its programs are enqueued as they are), a
// store in prepare (build runs nothing on the device), a typed access to a tensor, measurement mode, and the
// nondeterministic op00_saxpy and op01_adam variants judged by the harness (no TT tolerance key for nondeterministic
// kernels yet).
#include <array>
#include <bit>
#include <cstdint>
#include <vector>

#include "layout.h"
#include "op.h"

namespace {

using namespace tt::tt_metal;
using bk::Status;
using bk::tt::OpCtx;
using bk::tt::Tensor;

constexpr auto kFidelity =
    tt::tt_metal::MathFidelity::HiFi4;  // every variant's (fidelity_not_registered's kernel differs)

// The operations of device/probe.cpp.
enum Code : uint32_t {
  kCount = 0,
  kCopy = 1,
  kFill = 2,
  kSet = 3,
  kPull = 4,
  kSign = 5,
  kAddOne = 6,
  kAccumulate = 7,
  kSpin = 8,
  kScale = 9,
  kAxpy = 10,
  kNeighbor = 11
};
enum When : uint32_t { kAlways = 0, kInLaunch = 1, kFromLaunch = 2 };

struct Op {
  Code code;
  std::array<uint32_t, 6> operands;
  When when = kAlways;
  uint32_t launch = 0;
};

constexpr uint32_t kBefore = 0xFFFFFFFFu;  // page -1: the last guard page before the first tile
constexpr uint32_t kTileElements = 1024;
constexpr uint32_t kBlockPages = 4;  // no_bound_check's block: whole blocks of 4 tiles

// One program: device/probe.cpp on core (0, 0) over buffers (an operation names a buffer by its index here), running
// ops, with a circular buffer of two Float32 tiles for its L1. extra adds to the program before it is added.
void add_probe(OpCtx& c, const std::vector<const Tensor*>& buffers, const std::vector<Op>& ops,
               uint32_t circular_buffer_bytes = 2 * 4096) {
  Program program = CreateProgram();
  const CoreCoord core{0, 0};
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(circular_buffer_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float32}})
                           .set_page_size(tt::CBIndex::c_0, 4096));
  const KernelHandle kernel =
      CreateKernel(program, c.kernel_path("probe.cpp"), core,
                   DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
  std::vector<uint32_t> args{static_cast<uint32_t>(buffers.size())};
  for (const Tensor* buffer : buffers) args.push_back(buffer->address());
  args.push_back(c.device().get_clock_rate_mhz());
  args.push_back(static_cast<uint32_t>(ops.size()));
  for (const Op& op : ops) {
    args.insert(args.end(), {op.code, op.when, op.launch});
    args.insert(args.end(), op.operands.begin(), op.operands.end());
  }
  SetRuntimeArgs(program, kernel, core, args);
  c.add_program(std::move(program));
}

// The page and the position in it of element flat of tensor t (layout.h).
std::pair<uint32_t, uint32_t> where(const Tensor& t, int64_t flat) {
  const int64_t index = bk::tt::TensorLayout(t.shape(), t.view(), t.format()).tiled_index(flat);
  return {static_cast<uint32_t>(index / kTileElements), static_cast<uint32_t>(index % kTileElements)};
}

const Tensor& launches(OpCtx& c) { return c.alloc("launches", 4); }

uint32_t bits(float value) { return std::bit_cast<uint32_t>(value); }

// --- No output, not implemented, errors ---------------------------------------------------------------------------

Status write_nothing(OpCtx&) { return Status::Ok; }
Status not_implemented(OpCtx&) { return Status::NotImplemented; }

// A launch the device refuses: a circular buffer larger than a core's L1 (1.5 MiB on a p150a).
Status too_many_threads(OpCtx& c) {
  add_probe(c, {}, {}, 4 * 1024 * 1024);
  return Status::Ok;
}

Status alloc_in_prepare(OpCtx& c) {
  c.alloc("scratch", 64);
  c.alloc("scratch", 64);  // found again by name
  return Status::Ok;
}

Status unknown_tensor(OpCtx& c) {
  c.in("no_such_tensor");
  return Status::Ok;
}

// A compute kernel at a math fidelity the registration does not give (LoFi, registered HiFi4).
Status fidelity_not_registered(OpCtx& c) {
  Program program = CreateProgram();
  CreateKernel(program, c.kernel_path("no_compute.cpp"), CoreCoord{0, 0},
               ComputeConfig{.math_fidelity = tt::tt_metal::MathFidelity::LoFi});
  c.add_program(std::move(program));
  return Status::Ok;
}

// A compute kernel that does not compile (device/broken_compute.cpp): the run ends before its first launch.
Status kernel_does_not_build(OpCtx& c) {
  Program program = CreateProgram();
  CreateKernel(program, c.kernel_path("broken_compute.cpp"), CoreCoord{0, 0},
               ComputeConfig{.math_fidelity = kFidelity});
  c.add_program(std::move(program));
  return Status::Ok;
}

// --- The timed interval -------------------------------------------------------------------------------------------

Status spin_2ms(OpCtx& c) {
  add_probe(c, {}, {{kSpin, {2000000}}});
  return Status::Ok;
}

Status spin_1ms_then_2ms(OpCtx& c) {
  add_probe(c, {}, {{kSpin, {1000000}}});
  add_probe(c, {}, {{kSpin, {2000000}}});
  return Status::Ok;
}

Status empty_launch(OpCtx& c) {
  add_probe(c, {}, {});
  return Status::Ok;
}

// The work of one restore (y copied, here into a scratch buffer) and of one poison (out filled with 0xFF bytes).
Status copy_once(OpCtx& c) {
  const Tensor& y = c.in("y");
  const Tensor& copy = c.alloc("copy", static_cast<size_t>(y.numel()) * 4);
  add_probe(c, {&y, &copy}, {{kCopy, {0, 1, y.num_tiles()}}});
  return Status::Ok;
}

Status fill_once(OpCtx& c) {
  const Tensor& out = c.out("out");
  add_probe(c, {&out}, {{kFill, {0, out.num_tiles(), 0xFFFFFFFFu}}});
  return Status::Ok;
}

// --- Every launch: determinism ------------------------------------------------------------------------------------

// out filled with the launch count, as a float32.
Status count_launches(OpCtx& c) {
  const Tensor& out = c.out("out");
  add_probe(c, {&launches(c), &out}, {{kCount, {0}}, {kFill, {1, out.num_tiles(), 0, 1}}});
  return Status::Ok;
}

// out filled with the bits first in launch 1 and later from launch 2 on.
template <uint32_t first, uint32_t later>
Status bits_change(OpCtx& c) {
  const Tensor& out = c.out("out");
  add_probe(c, {&launches(c), &out},
            {{kCount, {0}},
             {kFill, {1, out.num_tiles(), first}, kInLaunch, 1},
             {kFill, {1, out.num_tiles(), later}, kFromLaunch, 2}});
  return Status::Ok;
}

// op01_adam (p, m, v in place): 1 added to v[0, 0] in launch 2 alone.
Status change_v_in_launch_2(OpCtx& c) {
  const Tensor& v = c.out("v");
  const auto [page, position] = where(v, 0);
  add_probe(c, {&launches(c), &v}, {{kCount, {0}}, {kAddOne, {1, page, position}, kInLaunch, 2}});
  return Status::Ok;
}

// --- Stores into an input -----------------------------------------------------------------------------------------

// out = |x|, and x[0] made -|x[0]| (sign) or |x[0]| again (back): when 0 never, 1 every launch, 2 in launch 2,
// 3 in launch 2 and back in launch 3.
template <int when>
Status input_store(OpCtx& c) {
  const Tensor& x = c.in("x");
  const Tensor& out = c.out("out");
  const auto [page, position] = where(x, 0);
  std::vector<Op> ops{{kCount, {0}}, {kCopy, {1, 2, x.num_tiles(), 1}}};
  if (when == 1) ops.push_back({kSign, {1, page, position, 1}});
  if (when >= 2) ops.push_back({kSign, {1, page, position, 1}, kInLaunch, 2});
  if (when == 3) ops.push_back({kSign, {1, page, position, 0}, kInLaunch, 3});
  add_probe(c, {&launches(c), &x, &out}, ops);
  return Status::Ok;
}

// out = |x|, and 1.0 stored into the last element of x's last tile, bottom right (row 31, column 31): padding on a case
// whose x does not fill its last tile (1000 elements); in every launch (when 1) or in launch 2 alone (when 2).
template <int when>
Status input_padding_store(OpCtx& c) {
  const Tensor& x = c.in("x");
  const Tensor& out = c.out("out");
  std::vector<Op> ops{{kCount, {0}}, {kCopy, {1, 2, x.num_tiles(), 1}}};
  const Op store{kSet, {1, x.num_tiles() - 1, kTileElements - 1, 1, 0x3f800000u}};
  ops.push_back(when == 1 ? store : Op{store.code, store.operands, kInLaunch, 2});
  add_probe(c, {&launches(c), &x, &out}, ops);
  return Status::Ok;
}

Status add_one_to_g(OpCtx& c) {
  const Tensor& g = c.in("g");
  const auto [page, position] = where(g, 0);
  add_probe(c, {&g}, {{kAddOne, {0, page, position}}});
  return Status::Ok;
}

// op02_softmax_ce: 7 into t[0], its int32 labels.
Status store_into_t(OpCtx& c) {
  const Tensor& t = c.in("t");
  const auto [page, position] = where(t, 0);
  add_probe(c, {&t}, {{kSet, {0, page, position, 1, 7}}});
  return Status::Ok;
}

Status add_one_in_place(OpCtx& c) {
  std::vector<const Tensor*> buffers;
  std::vector<Op> ops;
  for (const char* name : {"p", "m", "v"}) {
    const Tensor& t = c.out(name);
    const auto [page, position] = where(t, 0);
    ops.push_back({kAddOne, {static_cast<uint32_t>(buffers.size()), page, position}});
    buffers.push_back(&t);
  }
  add_probe(c, buffers, ops);
  return Status::Ok;
}

// --- Out-of-range accesses ----------------------------------------------------------------------------------------

// out = x, tile by tile (op01_relu_fwd's result where x has no negative element): the control. Then, as asked, a
// store of count zeros at page `page` from position `first` of buffer `buffer` (0 x, 1 out, 2 the scratch buffer).
Status copy_and_write(OpCtx& c, uint32_t buffer, uint32_t page, uint32_t first, uint32_t count, bool scratch = false) {
  const Tensor& x = c.in("x");
  const Tensor& out = c.out("out");
  std::vector<const Tensor*> buffers{&x, &out};
  if (scratch) buffers.push_back(&c.alloc("scratch", 16 * 4));
  std::vector<Op> ops{{kCopy, {0, 1, x.num_tiles()}}};
  if (count > 0) ops.push_back({kSet, {buffer, page, first, count, 0}});
  add_probe(c, buffers, ops);
  return Status::Ok;
}

Status copy_x(OpCtx& c) { return copy_and_write(c, 0, 0, 0, 0); }
Status write_after_end_1(OpCtx& c) { return copy_and_write(c, 1, c.out("out").num_tiles(), 0, 1); }
Status write_after_end_block(OpCtx& c) { return copy_and_write(c, 1, c.out("out").num_tiles(), 0, kTileElements); }
Status write_before_start_1(OpCtx& c) { return copy_and_write(c, 1, kBefore, kTileElements - 1, 1); }
Status write_before_start_block(OpCtx& c) { return copy_and_write(c, 1, kBefore, 0, kTileElements); }
Status write_after_input(OpCtx& c) { return copy_and_write(c, 0, c.in("x").num_tiles(), 0, 1); }
Status write_after_scratch(OpCtx& c) { return copy_and_write(c, 2, 1, 0, 1, true); }

// The copy one page too far: out's first guard page after its end takes x's (x's marker).
Status copy_one_past_end(OpCtx& c) {
  const Tensor& x = c.in("x");
  add_probe(c, {&x, &c.out("out")}, {{kCopy, {0, 1, x.num_tiles() + 1}}});
  return Status::Ok;
}

// The control's output, but one element read out of range: out's last element from x's first guard element after its
// end, or out[0] from the last guard element before its start (NaN either way).
template <bool after_end>
Status read_out_of_range(OpCtx& c) {
  const Tensor& x = c.in("x");
  const Tensor& out = c.out("out");
  const auto [page, position] = where(out, after_end ? out.numel() - 1 : 0);
  const uint32_t source_page = after_end ? x.num_tiles() : kBefore;
  const uint32_t source_position = after_end ? 0 : kTileElements - 1;
  add_probe(c, {&x, &out},
            {{kCopy, {0, 1, x.num_tiles()}}, {kPull, {0, source_page, source_position, 1, page, position}}});
  return Status::Ok;
}

// op00_saxpy on whole blocks of kBlockPages tiles, the last one past the end when the tiles are not a whole number of
// blocks: it reads x's and y's guard pages there (NaN) and writes y's.
Status no_bound_check(OpCtx& c) {
  const Tensor& x = c.in("x");
  const uint32_t pages = (x.num_tiles() + kBlockPages - 1) / kBlockPages * kBlockPages;
  add_probe(c, {&x, &c.out("y")}, {{kAxpy, {0, 1, pages, bits(c.param_f32("a"))}}});
  return Status::Ok;
}

// --- Several programs in one launch -------------------------------------------------------------------------------

// out = 0 (a program of its own), then out += x (another); without the first, out starts as the poison and stays NaN.
template <bool zero_fill>
Status accumulate(OpCtx& c) {
  const Tensor& x = c.in("x");
  const Tensor& out = c.out("out");
  if (zero_fill) add_probe(c, {&out}, {{kFill, {0, out.num_tiles(), 0}}});
  add_probe(c, {&x, &out}, {{kAccumulate, {0, 1, x.num_tiles()}}});
  return Status::Ok;
}

// op00_saxpy in two programs: a * x into a scratch buffer, then y += it.
Status two_pass(OpCtx& c) {
  const Tensor& x = c.in("x");
  const Tensor& y = c.out("y");
  const Tensor& ax = c.alloc("ax", static_cast<size_t>(x.numel()) * 4);
  add_probe(c, {&x, &ax}, {{kScale, {0, 1, x.num_tiles(), bits(c.param_f32("a"))}}});
  add_probe(c, {&ax, &y}, {{kAccumulate, {0, 1, x.num_tiles()}}});
  return Status::Ok;
}

// --- The view and the padding (backends/tt/op.h) ------------------------------------------------------------------

// out's tile element (row, column) = x's tile element (row + 1, column + 1), both wrapping within the tile: the last
// row and column of a matrix that is not 32 x 32 read its padding, and with the view flat the planes' rows that share a
// tile read each other.
Status neighbor(OpCtx& c) {
  const Tensor& x = c.in("x");
  add_probe(c, {&x, &c.out("out")}, {{kNeighbor, {0, 1, x.num_tiles()}}});
  return Status::Ok;
}

// --- The float32 path through the SFPU (tests/test_tt_device.py) -----------------------------------------------------

// y = x (unpacked and packed, or also through the SFPU), x + y, x * y or x * a (device/fp32_sfpu.cpp) on Float32 tiles,
// through one Tensix core: x and y unpacked into the destination registers, one SFPU operation, the result packed. The
// circular buffers, processors and NoCs are those of backends/tt/host/op00_saxpy_naive.cpp. How the registers are set
// up:
//   kUnpackToDest: fp32_dest_acc_en, and x's and y's circular buffers unpacked straight into the destination registers
//                  (UnpackToDestMode::UnpackToDestFp32)
//   kDest32:       fp32_dest_acc_en, the unpacker's default (through its source registers)
//   kDest16:       every default (fp32_dest_acc_en false), what a kernel author gets without asking
enum class Fp32Op { kCopy, kSfpuCopy, kAdd, kMul, kMulScalar };
enum class Fp32Registers { kUnpackToDest, kDest32, kDest16 };

template <Fp32Op op, Fp32Registers registers>
Status fp32_path(OpCtx& c) {
  const Tensor& x = c.in("x");
  const Tensor& y = c.out("y");  // in place
  const CoreCoord core{0, 0};
  const uint32_t n_tiles = x.num_tiles(), tile = x.tile_bytes();
  Program program = CreateProgram();
  for (const tt::CBIndex cb : {tt::CBIndex::c_0, tt::CBIndex::c_1, tt::CBIndex::c_16}) {
    CreateCircularBuffer(program, core,
                         CircularBufferConfig(2 * tile, {{cb, tt::DataFormat::Float32}}).set_page_size(cb, tile));
  }
  std::vector<uint32_t> read_args, write_args;
  TensorAccessorArgs(x.buffer()).append_to(read_args);
  TensorAccessorArgs(y.buffer()).append_to(read_args);
  TensorAccessorArgs(y.buffer()).append_to(write_args);
  const DataMovementConfig reader{
      .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = read_args};
  const DataMovementConfig writer{
      .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = write_args};
  const KernelHandle read = CreateKernel(program, c.kernel_path("fp32_read.cpp"), core, reader);
  const KernelHandle write = CreateKernel(program, c.kernel_path("fp32_write.cpp"), core, writer);
  // What a host file writes for Float32 inputs computed in float32 (backends/tt/op.h quotes these lines): one mode per
  // circular buffer, UnpackToDestFp32 for each Float32 input's (here x's and y's), and fp32_dest_acc_en.
  std::vector<tt::tt_metal::UnpackToDestMode> unpack(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
  if (registers == Fp32Registers::kUnpackToDest) {
    unpack[tt::CBIndex::c_0] = unpack[tt::CBIndex::c_1] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
  }
  ComputeConfig config{.math_fidelity = c.math_fidelity(), .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack};
  if (registers == Fp32Registers::kDest16) {
    config = ComputeConfig{.math_fidelity = c.math_fidelity()};  // the other fields at their defaults
  }
  config.defines = {{op == Fp32Op::kCopy       ? "BK_FP32_COPY"
                     : op == Fp32Op::kSfpuCopy ? "BK_FP32_SFPU_COPY"
                     : op == Fp32Op::kAdd      ? "BK_FP32_ADD"
                     : op == Fp32Op::kMul      ? "BK_FP32_MUL"
                                               : "BK_FP32_MUL_SCALAR",
                     "1"}};
  const KernelHandle compute = CreateKernel(program, c.kernel_path("fp32_sfpu.cpp"), core, config);
  SetRuntimeArgs(program, read, core, {x.address(), y.address(), n_tiles});
  SetRuntimeArgs(program, write, core, {y.address(), n_tiles});
  SetRuntimeArgs(program, compute, core, {n_tiles, bits(c.param_f32("a"))});
  c.add_program(std::move(program));
  return Status::Ok;
}

}  // namespace

#define BK_CHECK(op, variant, build, det, ...) \
  BK_REGISTER_TT(op, variant, build,           \
                 {.precision = "fp32",         \
                  .deterministic = det,        \
                  .math_fidelity = kFidelity,  \
                  .format = tt::DataFormat::Float32 __VA_OPT__(, ) __VA_ARGS__})

BK_CHECK(op00_saxpy, write_nothing, write_nothing, true);
BK_CHECK(op01_relu_fwd, write_nothing, write_nothing, true);
BK_CHECK(op01_relu_fwd, prepare_not_implemented, not_implemented, true);
BK_CHECK(op01_relu_fwd, too_many_threads, too_many_threads, true);
BK_CHECK(op01_relu_fwd, alloc_in_prepare, alloc_in_prepare, true);
BK_CHECK(op01_relu_fwd, unknown_tensor, unknown_tensor, true);
BK_CHECK(op01_relu_fwd, unknown_tensor_in_prepare, unknown_tensor, true);
BK_CHECK(op01_relu_fwd, fidelity_not_registered, fidelity_not_registered, true);
BK_CHECK(op01_relu_fwd, kernel_does_not_build, kernel_does_not_build, true);
BK_CHECK(op01_relu_fwd, spin_2ms, spin_2ms, true);
BK_CHECK(op01_relu_fwd, spin_1ms_then_2ms, spin_1ms_then_2ms, true);
BK_CHECK(op00_saxpy, empty_launch, empty_launch, true);
BK_CHECK(op01_relu_fwd, empty_launch, empty_launch, true);
BK_CHECK(op01_relu_fwd, empty_launch_nondet, empty_launch, false);
BK_CHECK(op00_saxpy, copy_once, copy_once, true);
BK_CHECK(op01_relu_fwd, fill_once, fill_once, true);
BK_CHECK(op01_relu_fwd, count_launches, count_launches, true);
BK_CHECK(op01_relu_fwd, count_launches_nondet, count_launches, false);
BK_CHECK(op01_relu_fwd, negative_zero_in_launch_2, (bits_change<0x00000000u, 0x80000000u>), true);
BK_CHECK(op01_relu_fwd, nan_payload_in_launch_2, (bits_change<0x7fc00000u, 0x7fc00001u>), true);
BK_CHECK(op01_adam, last_output_differs_in_launch_2, change_v_in_launch_2, true);
BK_CHECK(op01_relu_fwd, input_store_none, input_store<0>, true);
BK_CHECK(op01_relu_fwd, input_store_every_launch, input_store<1>, true);
BK_CHECK(op01_relu_fwd, input_store_in_launch_2, input_store<2>, true);
BK_CHECK(op01_relu_fwd, input_store_and_back, input_store<3>, true);
BK_CHECK(op01_relu_fwd, input_padding_store_every_launch, input_padding_store<1>, true);
BK_CHECK(op01_relu_fwd, input_padding_store_in_launch_2, input_padding_store<2>, true);
BK_CHECK(op01_adam, input_store_into_g, add_one_to_g, true);
BK_CHECK(op02_softmax_ce, input_store_into_t, store_into_t, true);
BK_CHECK(op01_adam, add_one_in_place_every_launch, add_one_in_place, true);
BK_CHECK(op01_relu_fwd, copy_x, copy_x, true);
BK_CHECK(op01_relu_fwd, write_after_end_1, write_after_end_1, true);
BK_CHECK(op01_relu_fwd, write_after_end_block, write_after_end_block, true);
BK_CHECK(op01_relu_fwd, write_before_start_1, write_before_start_1, true);
BK_CHECK(op01_relu_fwd, write_before_start_block, write_before_start_block, true);
BK_CHECK(op01_relu_fwd, write_after_input, write_after_input, true);
BK_CHECK(op01_relu_fwd, write_after_scratch, write_after_scratch, true);
BK_CHECK(op01_relu_fwd, copy_one_past_end, copy_one_past_end, true);
BK_CHECK(op01_relu_fwd, read_after_end, read_out_of_range<true>, true);
BK_CHECK(op01_relu_fwd, read_before_start, read_out_of_range<false>, true);
BK_CHECK(op00_saxpy, no_bound_check, no_bound_check, true);
BK_CHECK(op01_relu_fwd, zero_fill_then_accumulate, accumulate<true>, true);
BK_CHECK(op01_relu_fwd, accumulate_without_zero_fill, accumulate<false>, true);
BK_CHECK(op00_saxpy, two_pass, two_pass, true);
BK_CHECK(op01_relu_fwd, neighbor_last_two, neighbor, true);
BK_CHECK(op01_relu_fwd, neighbor_last_two_padded, neighbor, true, .padding = {{"x", 7.0}});
BK_CHECK(op01_relu_fwd, neighbor_flat, neighbor, true, .view = bk::tt::View::Flat);
BK_CHECK(op01_relu_fwd, neighbor_flat_padded, neighbor, true, .view = bk::tt::View::Flat, .padding = {{"x", 7.0}});
BK_CHECK(op00_saxpy, fp32_copy_unpack_to_dest, (fp32_path<Fp32Op::kCopy, Fp32Registers::kUnpackToDest>), true);
BK_CHECK(op00_saxpy, fp32_copy_dest32, (fp32_path<Fp32Op::kCopy, Fp32Registers::kDest32>), true);
BK_CHECK(op00_saxpy, fp32_copy_dest16, (fp32_path<Fp32Op::kCopy, Fp32Registers::kDest16>), true);
BK_CHECK(op00_saxpy, fp32_sfpu_copy_unpack_to_dest, (fp32_path<Fp32Op::kSfpuCopy, Fp32Registers::kUnpackToDest>), true);
BK_CHECK(op00_saxpy, fp32_sfpu_copy_dest32, (fp32_path<Fp32Op::kSfpuCopy, Fp32Registers::kDest32>), true);
BK_CHECK(op00_saxpy, fp32_sfpu_copy_dest16, (fp32_path<Fp32Op::kSfpuCopy, Fp32Registers::kDest16>), true);
BK_CHECK(op00_saxpy, fp32_add_unpack_to_dest, (fp32_path<Fp32Op::kAdd, Fp32Registers::kUnpackToDest>), true);
BK_CHECK(op00_saxpy, fp32_add_dest32, (fp32_path<Fp32Op::kAdd, Fp32Registers::kDest32>), true);
BK_CHECK(op00_saxpy, fp32_add_dest16, (fp32_path<Fp32Op::kAdd, Fp32Registers::kDest16>), true);
BK_CHECK(op00_saxpy, fp32_mul_unpack_to_dest, (fp32_path<Fp32Op::kMul, Fp32Registers::kUnpackToDest>), true);
BK_CHECK(op00_saxpy, fp32_mul_dest32, (fp32_path<Fp32Op::kMul, Fp32Registers::kDest32>), true);
BK_CHECK(op00_saxpy, fp32_mul_dest16, (fp32_path<Fp32Op::kMul, Fp32Registers::kDest16>), true);
BK_CHECK(op00_saxpy, fp32_mul_scalar_unpack_to_dest, (fp32_path<Fp32Op::kMulScalar, Fp32Registers::kUnpackToDest>),
         true);
BK_CHECK(op00_saxpy, fp32_mul_scalar_dest32, (fp32_path<Fp32Op::kMulScalar, Fp32Registers::kDest32>), true);
BK_CHECK(op00_saxpy, fp32_mul_scalar_dest16, (fp32_path<Fp32Op::kMulScalar, Fp32Registers::kDest16>), true);
