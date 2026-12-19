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
//                                          for `run`, <out>/tt_profiler and <out>/tt_profiler/logs (<out> from --out,
//                                          made absolute; the launcher creates nothing there); for every other
//                                          command, <repository>/out/bk_tt_runtime/profiler and .../profiler/logs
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

#include <optional>
#include <string>
#include <string_view>
#include <tt-metalium/base_types.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>
#include <vector>

#include "bk/case.h"
#include "bk/registry.h"
#include "bk/status.h"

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
//   .precision      required: the precision of its tolerance key, e.g. "bf16" (letters, digits and _)
//   .deterministic  required: false when the order of additions can change between runs. There is no tolerance
//                   key for a nondeterministic TT variant yet: one registered false is listed `nondet`, and the
//                   tests then fail it for want of its key, until the key is decided.
//   .math_fidelity  required: LoFi, HiFi2, HiFi3 or HiFi4, the fidelity of its compute kernels, which the host file
//                   passes to ComputeConfig (OpCtx::math_fidelity). No default: ComputeConfig's own default
//                   (HiFi4) is never taken without a word. A variant without a compute kernel states one as well.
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
// .deterministic, .math_fidelity, .format missing or of a value not listed above; a .formats or .padding tensor name
// that is not letters, digits and _, or given twice; a NaN padding value; a padding value that is not exact in the
// format .formats gives its tensor, or, for a tensor without its own, neither in .format nor in Int32. What needs a
// case is checked when a run has read it, before the device is opened (exit 1): a .formats or .padding name that is
// not a tensor of the case, a .padding name that is not an input, a format that does not fit the tensor's dtype, and
// a padding value that is not exact in its tensor's format.
struct VariantInfo {
  std::string_view precision;
  std::optional<bool> deterministic;
  std::optional<MathFidelity> math_fidelity;
  std::optional<DataFormat> format;
  std::vector<TensorFormat> formats;
  View view = View::LastTwo;
  std::vector<TensorPadding> padding;
};

// What a host file's build function is given. For now it gives the registered math fidelity; the tensors, buffers
// and programs of a run come with bk_tt's iteration path, which is not there yet (bk_tt runs no kernel yet).
class OpCtx {
 public:
  // The registration's .math_fidelity: what the host file passes as ComputeConfig's math_fidelity.
  virtual MathFidelity math_fidelity() const = 0;

 protected:
  ~OpCtx() = default;
};

// The host function of a kernel variant: builds the op's programs (circular buffers, cores, kernels and their
// arguments), once, outside the timer. NotImplemented ends the run like a stub (exit 2).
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
