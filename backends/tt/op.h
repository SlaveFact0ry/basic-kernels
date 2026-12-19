// What a per-op Tenstorrent host file (host/<op>_<variant>.cpp) includes: the context its build function is given,
// the registration of a kernel variant with the fields of its device tensors, and the macro that registers it. The
// host file says how to run the op (circular buffers, cores, kernels and their arguments, the programs); the runner
// does everything else.
//
// The runner bk_tt is two parts. build/<preset>/bin/bk_tt is a small launcher that links no TT library: it sets the
// environment below and only then loads the runner, libexec/libbk_tt_runner.so (a shared library that links TT-Metalium
// and the host files; it is not a program of its own), because the TT library reads some of these variables while it
// initialises, before any code of the runner runs. The launcher sets, for every command, overwriting a value already
// there:
//
//   TRACY_ONLY_LOCALHOST=1                 the profiler client in the TT library (Tracy) listens on the loopback only
//   TRACY_NO_SYS_TRACE=1                   ... and does not sample the process (10 kHz, through perf events)
//   TT_METAL_CACHE=<build>/tt-cache        the kernels the TT runtime compiles (not the user's cache directory)
//   TT_METAL_INSPECTOR=0                   no inspector logs ...
//   TT_METAL_INSPECTOR_RPC=0               ... and no inspector server
//   TMPDIR=<repository>/out/bk_tt_runtime/tmp
//                                          the temporary files of the kernel compilers (the launcher creates it)
//   TT_METAL_PROFILER_DIR, TT_METAL_LOGS_PATH
//                                          for `run`, <repository>/out/bk_tt_runtime/runs/<pid>/tt_profiler and
//                                          .../logs (the launcher's process id), which the runner moves to
//                                          <out>/tt_profiler when the run ends well and removes when it fails
//                                          (run_files.h); for every other command, <repository>/out/bk_tt_runtime/
//                                          profiler and .../profiler/logs
//   TT_LOGGER_FILE=<repository>/out/bk_tt_runtime/logs/tt_metal.log
//                                          the TT library's own log of the last command that logged (stdout
//                                          otherwise; created when it first logs, which a run does while it opens the
//                                          device, so not under --out: a run whose device cannot be opened writes
//                                          nothing there)
//   TT_METAL_SHM_TRACKING_DISABLED=1       no segment in /dev/shm for tt-smi's view of the card's memory
//   OMPI_MCA_btl=self, OMPI_MCA_shmem=mmap MPI, which the TT library starts when it opens the device: no TCP
//                                          listener on every interface, nothing in /dev/shm (its session directory
//                                          is under TMPDIR)
//   HWLOC_COMPONENTS=-gl,-opencl           no GPU driver loaded when MPI lists the machine's devices
//   TT_METAL_RUNTIME_ROOT                  the TT-Metalium checkout this build was configured with ($TT_METAL_HOME at
//                                          configure time) when it is not set; when it is set, it must name that
//                                          same directory
//
// The same profiler client also announces itself on the local network, and nothing in this build turns that off (its
// switch is a compile-time one): every bk_tt command that loads the TT library sends UDP datagrams of 26 bytes to
// 255.255.255.255, port 8086 (Tracy's discovery broadcast: its version, its port, its protocol number, the process id,
// the seconds since it started and the program name, bk_tt): one when the client starts, again about every 3 s while
// the process runs, and one when it ends (a command of a fraction of a second may send only that last one). Its TCP
// listener (port 8086) is bound to the loopback.
//
// The launcher refuses to start (exit 1, "bk_tt: error: <reason>" as the last line of stderr, before any TT library is
// loaded) when TT_METAL_TDP_LIMIT_WATTS is set (the TT runtime would change the card's power limit, which stays
// until the chip is reset, after this process), when TT_METAL_RUNTIME_ROOT names another directory, and when the
// root has no runtime/sfpi (the kernel compiler the checkout requires; without it the runtime would fall back to
// another compiler without a word).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>  // what a host file builds with: CreateProgram, CreateKernel, ...
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>
#include <vector>

#include "bk/case.h"
#include "bk/registry.h"
#include "bk/status.h"
#include "bk/tensor.h"

namespace bk::tt {

using ::tt::DataFormat;
using ::tt::tt_metal::MathFidelity;

// How the device sees a tensor of the case: as a matrix (or a batch of matrices) cut into 32x32 tiles, each dimension
// of the matrix padded with the tensor's padding value up to a multiple of 32. A tensor of rank 1, length N, is the
// matrix (ceil(N / 32), 32) in both views. The human's TT kernels rely on this layout.
//
//   LastTwo (the default): a tensor of rank 2 or more is a batch of matrices, its last two dimensions; the leading
//     dimensions count the matrices. A (B, 30, 24, 24) tensor is B * 30 matrices of 24 x 24, each padded to 32 x 32:
//     one tile per (n, c) plane, tile n * 30 + c, rows and columns 24..31 of every tile padding (56 % of a tile used;
//     3000 tiles for B = 100). A per-channel sum or a 2x2 pooling window never crosses a tile.
//   Flat: the tensor folded to one matrix, (product of the leading dimensions) x (last dimension), then padded. The
//     same (B, 30, 24, 24) tensor is the matrix (B * 720, 24), padded to (B * 720, 32): 32 consecutive image rows per
//     tile, so the planes share tiles (tile 0 holds rows 0..23 of plane (0, 0) and rows 0..7 of plane (0, 1)), and
//     columns 24..31 are padding (75 % used; 2250 tiles for B = 100).
//
// A tensor of rank 2 is the same matrix in both views.
//
// Within a tile (backends/tt/layout.h has the whole rule, the pinned TT-Metalium's tilize): element (r, c) of a matrix
// is in tile (r / 32, c / 32), tiles row by row, at position (r % 32 / 16) * 512 + (c % 32 / 16) * 256 + (r % 16) * 16
// + c % 16 of its 1024 (four 16x16 faces: top left, top right, bottom left, bottom right, each row by row).
//
// The labels. An int32 tensor, such as op02_softmax_ce's labels t of shape (B), is Int32 on the device (4096 bytes a
// tile), laid out by the same rule, its values as they are: t[b] is element (b / 32, b % 32) of the matrix
// (ceil(B / 32), 32), so in tile b / 1024 at position (b / 32 % 32 / 16) * 512 + (b % 32 / 16) * 256 + (b / 32 % 16) *
// 16 + b % 16 (for B <= 1024, all in tile 0). A data movement kernel reads it as an int32 at that position of the
// tile's page; Int32 is also a circular buffer format of the compute kernels. Every tensor thus has one layout, which
// the runner's guards, poisoning and input check treat alike. The padding default, 0, is also a class: a kernel that
// has to tell padding apart registers another value, e.g. .padding = {{"t", -1}}.
enum class View { LastTwo, Flat };

// A tensor's own device format (VariantInfo::formats).
struct TensorFormat {
  std::string_view tensor;  // a tensor name of the op's cases: letters, digits and _
  DataFormat format;
};

// The value of a tensor's padding elements (VariantInfo::padding).
struct TensorPadding {
  std::string_view tensor;  // an input of the op's cases (an in-place tensor included)
  double value;
};

// What a TT kernel variant registers (BK_REGISTER_TT), field by field in this order; the designated initializers name
// the fields they set and the others keep their defaults.
//
//   .precision      required: what `list` shows in its precision column: "bf16" when any tensor of the variant is
//                   Float16_b (.format or .formats), "fp32" otherwise; the harness fails the variant's tests when it
//                   is another, and bk_tt refuses it (below). It is not the key of the outputs' tolerances: the
//                   harness judges each output with the table of its own format (Float32: ("tt", "fp32", "det");
//                   Float16_b: ("tt", "bf16", "det")), the inputs rounded as registered and the reference recomputed
//                   from them.
//   .deterministic  required: false when the order of additions can change between runs. There is no tolerance
//                   key for a nondeterministic TT variant yet: one registered false is listed `nondet`, and the
//                   tests then fail it for want of its key, until the key is decided.
//   .math_fidelity  required: LoFi, HiFi2, HiFi3 or HiFi4, the fidelity of its compute kernels, which the host file
//                   passes to ComputeConfig (OpCtx::math_fidelity). No default: ComputeConfig's own default
//                   (HiFi4) is never taken without a word. A variant without a compute kernel states one as well.
//                   The runner reads the fidelity of every compute kernel back from the built programs
//                   (tt::tt_metal::detail::collect_kernel_meta, in the public header program.hpp) and ends the run
//                   with exit 1 before its first launch when one differs.
//   .format         required: Float32 or Float16_b, the device format of every float32 tensor without its own.
//                   The harness gives a Float16_b input only values that bfloat16 represents exactly (it rounds
//                   them, and judges the outputs against the reference recomputed from them); bk_tt rounds
//                   nothing and refuses any other value.
//   .formats        default none: a tensor's own format, {{"m", DataFormat::Float32}, ...}: Float32 or Float16_b for
//                   a float32 tensor, Int32 for an int32 tensor (the labels). An int32 tensor without its own is
//                   Int32.
//   .view           default View::LastTwo; View::Flat folds every tensor of the variant to one matrix (View).
//   .padding        default 0 for every tensor: a tensor's padding value, {{"x", -INFINITY}, ...}, written into the
//                   padding elements of an input on the device (an in-place tensor's included, also when it is
//                   restored between launches). It must be exactly a value of the tensor's
//                   format: a float32 for Float32, a bfloat16 (a float32 whose low 16 bits are 0) for Float16_b,
//                   -inf and inf included; an integer for Int32; never NaN. Example: a kernel that takes the
//                   maximum of each tile row of op02_softmax_ce's x (B, 10) reads 22 padding columns per row; with
//                   the default 0, a row of negative logits would have the maximum 0, so the variant registers
//                   .padding = {{"x", -INFINITY}}.
//
// A registration is checked when the runner starts (exit 1, one line per registration, every command): .precision,
// .deterministic, .math_fidelity, .format missing or of a value not listed above; a .precision that the formats
// contradict where they decide it without a case ("bf16" when .formats gives a tensor Float16_b, or .format is
// Float16_b and .formats gives none Float32; "fp32" when .format is Float32 and .formats gives none Float16_b; "bf16"
// or "fp32" otherwise); a .formats or .padding tensor name that is not letters, digits and _, or given twice; a NaN
// padding value; a padding value that is not exact in the format .formats gives its tensor, or, for a tensor without
// its own, neither in .format nor in Int32. What needs a case is checked when a run has read it, before the device is
// opened (exit 1): a .formats or .padding name that is not a tensor of the case, a .padding name that is not an input,
// a format that does not fit the tensor's dtype, a .precision that the formats of the case's tensors contradict (with
// .format Float16_b, "fp32" exactly when .formats gives every float32 tensor of the case Float32), and a padding value
// that is not exact in its tensor's format.
//
// A Float32 tensor computed in float32. A compute kernel reads an input's tiles through the unpacker. With every
// default (ComputeConfig's fp32_dest_acc_en false) it computes in bfloat16: each operand of a Float32 tile truncated to
// 7 significand bits, each result cut to bfloat16 in 16-bit destination registers: truncated after a copy,
// add_binary_tile and mul_unary_tile, rounded to nearest even after mul_binary_tile. fp32_dest_acc_en = true makes the
// destination registers float32, but an input still passes the unpacker's source registers as TF32 and loses the low
// 13 bits of its significand (truncated): 10 are left. Its 24 bits reach the SFPU only when the input's circular buffer
// is also unpacked straight into the destination registers, UnpackToDestFp32 for each Float32 input's circular buffer;
// the host file's lines, as the check variants (checks/iteration_variants.cpp, fp32_path) write them for x and y:
//
//   std::vector<tt::tt_metal::UnpackToDestMode> unpack(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
//   unpack[tt::CBIndex::c_0] = unpack[tt::CBIndex::c_1] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
//   ComputeConfig config{.math_fidelity = c.math_fidelity(), .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack};
//
// With both, a tile copied (copy_tile, pack_tile) keeps every bit pattern, and the SFPU's add_binary_tile,
// mul_binary_tile and mul_unary_tile give IEEE binary32 results rounded to nearest even on normal numbers, with three
// departures: subnormal operands are read as zero, and a subnormal result becomes a zero (a sum's of its sign, a
// product's of either sign); a product whose IEEE value is a zero, from a zero operand (or one read as zero) or from an
// underflow past the subnormals, is +0 whatever the signs; a NaN result is 0x7fc00000. Observed with firmware bundle
// 19.11.0 and KMD 2.9.0 at the pinned TT-Metalium (tests/test_tt_device.py, the float32 path tests, pin it). The FPU's
// operations (add_tiles, matmul_tiles, ...) read their operands from the source registers, which hold TF32 at most (the
// pinned LLK's cunpack_common.h; not measured here).
struct VariantInfo {
  std::string_view precision;
  std::optional<bool> deterministic;
  std::optional<MathFidelity> math_fidelity;
  std::optional<DataFormat> format;
  std::vector<TensorFormat> formats;
  View view = View::LastTwo;
  std::vector<TensorPadding> padding;
};

// A tensor of the case on the device, or a scratch buffer (OpCtx::alloc): its tiles in a DRAM buffer of the card,
// one page per tile, interleaved over the DRAM banks, with guard pages before and after them (backends/tt/buffer.h).
// A kernel reaches the tiles through an interleaved address generator, TensorAccessor(args, address(), page size),
// whose compile-time arguments come from TensorAccessorArgs(t.buffer()): page i of the tensor is tile i of its layout
// (View above), i from 0 to num_tiles() - 1. address() is the first tile's, past the guard pages; the buffer's own
// address (t.buffer().address()) is the start of the guard pages and is never what a kernel takes.
//
// Out of range. Up to 8 pages after the last tile, and up to 8 pages before the first (a page index that wraps below
// 0, as the address generators' uint32 page index does), are guard pages: a read there reads NaN (a bfloat16 NaN for
// Float16_b), and a write there ends the run with exit 1 when the runner checks the guards after the launch. Not
// caught: a write into a tile's padding elements (they belong to no element of the tensor): an output's padding is
// left out when it is downloaded, so such a write changes nothing the comparison sees; an input's padding is compared
// with what was uploaded after the last launch, with the rest of the input (exit 1). Also not caught: an access more
// than 8 pages away, which lands in another buffer or in none, and an access within a page at an offset past its
// end, which lands in the page B pages further on in the same bank (B the device's DRAM banks). A write farther out
// that lands in a neighbouring buffer's guard pages is caught, but under that buffer's name (a write 8 pages past x's
// end may be reported as the guard before the start of out); the message says so.
class Tensor {
 public:
  virtual const std::string& name() const = 0;
  virtual Dtype dtype() const = 0;         // the case's: F32, or I32 for the labels
  virtual const Shape& shape() const = 0;  // the case's
  int64_t numel() const { return element_count(shape()); }

  virtual DataFormat format() const = 0;   // its device format (VariantInfo: .formats, else .format or Int32)
  virtual View view() const = 0;           // the registration's .view
  virtual Shape padded_shape() const = 0;  // as the device holds it (View above)
  virtual uint32_t num_tiles() const = 0;
  virtual uint32_t tile_bytes() const = 0;  // a page: 4096 for Float32 and Int32, 2048 for Float16_b

  // The address of its first tile, the base address a kernel's address generator takes.
  virtual uint32_t address() const = 0;
  // The device buffer, for TensorAccessorArgs (interleaved DRAM, page size tile_bytes()).
  virtual const ::tt::tt_metal::distributed::MeshBuffer& buffer() const = 0;

 protected:
  ~Tensor() = default;
};

// What a host file's build function is given. A name that the case does not have, a param that is missing or of
// another type, and alloc outside build are errors: the runner exits 1 with the reason, "<op> <variant>: " first.
class OpCtx {
 public:
  // An input by its manifest name. An in-place tensor (a name in the manifest's inputs and expected, CONTEXT §6) is
  // an input and an output: in() and out() give the same buffer. A kernel must not write an input that is not in
  // place: the runner compares every such input, padding included, with what it uploaded after the last launch, and a
  // difference ends the run with exit 1 (common/include/bk/driver.h). Inputs are not restored between launches, so
  // every later launch reads the changed values, and a store whose bytes a later store puts back is not detected.
  virtual const Tensor& in(std::string_view name) const = 0;

  // An output by its manifest name. At the start of every iteration an in-place output holds its input's tiles (its
  // padding the registered padding value) and every other output holds 0xFF bytes in every tile (a NaN in Float32
  // and in Float16_b): the op writes all of its outputs, and any initialisation they need (zero-filling before an
  // accumulation) is part of the op, inside the timer. After every launch the runner downloads every output, outside
  // the timer; a variant registered .deterministic = true must give the same bits in every launch as in the first
  // (exit 1 otherwise).
  virtual const Tensor& out(std::string_view name) = 0;

  // A param of the manifest as float32 (an integer or a real number within its range) or as int64 (an integer).
  virtual float param_f32(std::string_view name) const = 0;
  virtual int64_t param_i64(std::string_view name) const = 0;

  // A scratch buffer under name: a tensor of rank 1, bytes / (its element's bytes) elements of format, in tiles as a
  // case's tensor is, zero-filled when created and then left as the op leaves it (no restore, no poison), with guard
  // pages as a case's tensor has. Created in build only; the same name and size give the same buffer again.
  virtual const Tensor& alloc(std::string_view name, size_t bytes, DataFormat format = DataFormat::Float32) = 0;

  // The absolute path of a kernel source, relative to the runner's kernel directory (backends/tt/kernels/), e.g.
  // c.kernel_path("dataflow/op00_saxpy_naive_read.cpp"), for CreateKernel.
  virtual std::string kernel_path(std::string_view relative) const = 0;

  // The open device, for the device's facts a host setting may need (its compute grid, its clock).
  virtual ::tt::tt_metal::distributed::MeshDevice& device() = 0;

  // Adds a program to the op body. Every iteration enqueues the programs in the order added, one after another on
  // the device's command queue, then waits for them (Finish): the op body. Its device time is the sum of the programs'
  // "DEVICE KERNEL DURATION [ns]" (the device profiler: from the first kernel's start to the last one's end, over
  // every core of the program); what the device does between them, and the dispatch of each, is not in it.
  virtual void add_program(::tt::tt_metal::Program program) = 0;

  // The registration's .math_fidelity: what the host file passes as ComputeConfig's math_fidelity. The runner reads
  // the fidelity of every compute kernel back from the programs once build returns, and a kernel of another fidelity
  // ends the run with exit 1.
  virtual MathFidelity math_fidelity() const = 0;

 protected:
  ~OpCtx() = default;
};

// The host function of a kernel variant: builds the op's programs (circular buffers, cores, kernels and their
// arguments), once, before the iterations and outside the timer; it runs nothing on the device. NotImplemented ends the
// run like a stub (exit 2), also under --selftest skip-op, which still builds. Once it returns, the runner compiles the
// programs' kernels (not under --selftest skip-op). A kernel that does not compile ends the run there with exit 1 and
// one line: "<op> <variant>: the kernels did not build: <file>:<line>: error: <message> (the compilers' messages:
// <repository>/out/bk_tt_runtime/logs/compile.log)", the compiler's first error, its file relative to the kernel
// directory (backends/tt/kernels/); the log holds all the compilers said. What they say of kernels that compile goes to
// compile.log in the run's tt_profiler/logs, never to stderr.
using Build = Status (*)(OpCtx&);

// The registration that BK_REGISTER_TT defines. Its constructor checks the TT fields (entry_problem).
struct Registration : bk::Registration {
  Registration(std::string_view op, std::string_view variant, Build build, VariantInfo info, std::string_view file,
               int line);

  std::string_view entry_problem() const override { return problem_; }

  Build build;
  VariantInfo fields;  // as registered; precision and deterministic are also in bk::Registration::info

 private:
  std::string problem_;  // every problem of the TT fields and of build, "; " between them; empty when none
};

// The names the pinned TT-Metalium gives these values ("Float16_b", "HiFi4"), and a value's padding text, the shortest
// that reads back as the same double ("-inf", "0.5").
std::string format_name(DataFormat format);
std::string fidelity_name(MathFidelity fidelity);
std::string padding_text(double value);
std::string_view view_name(View view);  // "last_two", "flat"

// Whether value is exactly a value of format: a float32 (an infinity included) for Float32, a bfloat16 (a float32 whose
// low 16 bits are 0) for Float16_b, an integer within int32's range for Int32; never NaN, nor for another format.
bool exact_in(double value, DataFormat format);

// The format of a tensor of the case for a variant: its own (.formats), else Int32 for an int32 tensor, else .format.
DataFormat tensor_format(const VariantInfo& info, std::string_view tensor, Dtype dtype);

// The problems of a registration against the case of a run (VariantInfo), one message each; empty when it fits.
std::vector<std::string> case_problems(const VariantInfo& info, const Case& case_);

}  // namespace bk::tt

// Registers a TT kernel variant of an op of ops.def, as one statement in the host file:
//
//   BK_REGISTER_TT(op00_saxpy, naive, build,
//                  {.precision = "bf16", .deterministic = true,
//                   .math_fidelity = tt::tt_metal::MathFidelity::HiFi4, .format = tt::DataFormat::Float16_b});
//
//   BK_REGISTER_TT(op02_softmax_ce, rowmax, build,
//                  {.precision = "bf16", .deterministic = true, .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
//                   .format = tt::DataFormat::Float16_b, .formats = {{"t", tt::DataFormat::Int32}},
//                   .view = bk::tt::View::LastTwo, .padding = {{"x", -INFINITY}}});
//
// build is the host function; the info is a braced list (VariantInfo), passed on as __VA_ARGS__ because of the commas
// inside it. Name the fidelity tt::tt_metal::MathFidelity (or bk::tt::MathFidelity): the TT headers also declare a
// global MathFidelity, deprecated, which a bare MathFidelity::HiFi4 finds with a warning. The op and the variant are
// names of letters, digits and _ (CONTEXT §3); anything else is a compile error with that rule as its message. Other
// problems are reported when the runner starts (exit 1): an op that is not a TT op of ops.def, a variant name of the
// runner's own kinds (stub, passthrough, passthrough_bf16, zeros), an (op, variant) registered twice, a build function
// that is null, and the problems of the fields (VariantInfo).
#define BK_REGISTER_TT(op, variant, ...) BK_DEFINE_REGISTRATION(::bk::tt::Registration, op, variant, __VA_ARGS__)
