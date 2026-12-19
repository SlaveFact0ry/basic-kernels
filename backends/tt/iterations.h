// The iteration path of bk_tt (bk::Iterations, common/include/bk/driver.h): a kernel's run, and every kind but stub
// under --selftest skip-op.
//
// When opened: the device, then one DRAM buffer per input, per output that is not in place and, during build, per
// scratch buffer (buffer.h: zero tiles, guard pages, the run's markers in that order); each input uploaded as tiles of
// its format, view and padding value (layout.h, op.h VariantInfo; the runner's own kinds: Float32, or Float16_b for
// passthrough_bf16, view last_two, padding 0; the labels Int32).
// - prepare: the host file's build, once (it runs nothing on the device); then the math fidelity of every compute
//   kernel of its programs against the registration's, and the profiler's limit below.
// - reset: every in-place tensor written with its input's tiles, every other output with 0xFF bytes, from the host,
//   each write waited for: outside the timer.
// - body: the programs enqueued in the order build added them (each in a MeshWorkload of its own, built once and
//   enqueued again in every iteration), then Finish: the driver's host wall clock spans exactly this.
// - device_ms: the device profiler's records of the body's programs (ReadMeshDeviceProfilerResults, then
//   experimental::GetLatestProgramsPerfData): one per program, else exit 1; the sum of their "DEVICE KERNEL DURATION
//   [ns]". A warm-up iteration's records are read and dropped at the next reset.
// - guards, download, download_input, input_padding_problem: the buffers read back whole (buffer.h).
// The device profiler is on in a timed kernel run only (runner.cpp sets its variables before the device opens).
#pragma once

#include <memory>
#include <vector>

#include "bk/case.h"
#include "bk/cli.h"
#include "bk/driver.h"
#include "bk/registry.h"
#include "bk/tensor.h"

namespace bk::tt {

// The kernel directory of this library (kernel_dir.cpp, compiled into each library with its own): the runner's
// backends/tt/kernels/, a check runner's own.
extern const char* const kKernelDir;

// Programs times launches above which a timed run is refused before its first launch.
// PROVISIONAL: the device profiler keeps every program's record of the run on the device and on the host until the
// device closes; 1000 bounds what a run asks of it until the profiler's own limit is known.
inline constexpr long long kMaxProfiledPrograms = 1000;

// Opens the device and the run's buffers, uploads the inputs (an Error for a value that the format cannot hold
// exactly comes before the device is opened).
std::unique_ptr<Iterations> open_tt_iterations(const Case& case_, const Variant& variant,
                                               const std::vector<HostTensor>& inputs, const RunArgs& args);

}  // namespace bk::tt
