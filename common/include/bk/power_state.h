// The performance state of the card a run computes on: its pstate and its memory and SM clocks, read through NVML
// (the NVIDIA Management Library, libnvidia-ml.so.1 of the driver), loaded when the run starts. Only reading: no
// setting of the card is changed. A timed run records a sample before its first timed launch and after each timed
// launch in timing.json's "power_state", in every mode; what bk_vk's busy work and bk_cuda's time-based warm-up did
// is recorded there too, and they run only in measurement mode (--measure, bk/driver.h).
//
// What "comparable" certifies: every one of those samples counts (it was taken late enough that NVML's reading is no
// longer from before the run, kNvmlRefresh) and has a memory clock of at least kMinMemClockRatio of the card's maximum,
// the state a CUDA process sits in; a run whose state at its timed launches was not observed is not comparable. What
// it does not: the core (SM) clock, which the state need not fix (with driver 580.196.11 the memory clock reached
// 9501 to 9751 MHz under bk_vk's work between launches while the SM clock varied with what ran on the card before,
// 1215-1365 MHz in runs started on a card idle for 20 s and up to 1860 MHz in runs started just after a CUDA process
// had used it, against 1695 MHz in a CUDA process: backends/vulkan/op.h), so a kernel bound by arithmetic rather than
// by memory can still take different times on two backends that are both comparable; the core clocks are recorded
// beside the memory clocks for that reason. Nor does it rule out a short drop: NVML's values refresh only about every
// 0.5 s, so a drop to a lower state that lasts less than one refresh, between samples or within one, is not seen, and
// such a run can still be recorded comparable. The pstate and the clocks come from separate NVML calls, which NVML
// refreshes at different moments: within one sample they can disagree for up to one refresh (P0 with 405 MHz was
// seen); only the memory clock decides. "comparable" qualifies the times only: no comparison of outputs depends on it.
//
// In measurement mode a run also records the processes on the card, before its first timed launch and after its last
// (processes_before, processes_after: name, type, memory; the runner's own process is left out), and is not
// comparable when either list holds a process outside kBaselineProcesses or could not be read (processes_reason). So
// a measured run is not comparable for any of three things: a memory clock below kMinMemClockRatio of the maximum, a
// timed sample not observed (missing, or too soon to count), a process on the card besides the baseline. A run
// without --measure reads no list (the three keys null) and its "comparable" is decided by the clocks alone.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace bk {

// The 16 bytes that name a GPU: CUDA's cudaDeviceProp::uuid and Vulkan's deviceUUID; NVML's UUID string is "GPU-"
// and the same bytes as 8-4-4-4-12 hexadecimal digits (measured with driver 580.196.11 for both APIs). Never printed.
using DeviceUuid = std::array<unsigned char, 16>;

// PROVISIONAL. A timed run is comparable when the memory clock of every sample at its timed launches is at least this
// fraction of the card's maximum memory clock: the state a CUDA process sits in, which counts as the reference. Basis,
// driver 580.196.11: the maximum memory clock is 9751 MHz (P0); a CUDA process sits at P2 with 9501 MHz under any load
// (0.974 of it), and the Vulkan runner's P3 has 5001 MHz (0.51). Reproduce the two figures with
// `nvidia-smi --query-gpu=clocks.max.memory --format=csv` and, while
// `uv run python scripts/with_device.py cuda -- build/cuda/bin/bk_cuda run op00_saxpy --variant naive --case
// cases/op00_saxpy/n4x --out <dir> --iters 3000` runs,
// `nvidia-smi --query-gpu=pstate,clocks.mem --format=csv -lms 200` (or the run's own power_state).
inline constexpr double kMinMemClockRatio = 0.97;

// PROVISIONAL. How long after the reader opened a sample is taken to show the state since the run began. Basis,
// driver 580.196.11: NVML's readings change on a grid of about 0.5 s (polled every 1 ms), and the card's state changes
// with the run's first work on it, so a reading can show the idle state from before the run for more than one grid
// step: a bk_cuda run that started on an idle card read P8 (405 MHz) at its first timed launch while its kernels ran
// at the reference state; NVML's first change came 0.28 to 0.60 s after the process started, and with 0.6 s here one
// 10 s run still counted a 405 MHz reading. Two grid steps.
inline constexpr std::chrono::milliseconds kNvmlRefresh{1000};

// The processes that may be on the card during a measured run without making it not comparable (decided by the
// repository owner): the desktop's display server and shell, which are always on this card as graphics-only processes.
// Any other process at either sample makes the run not comparable, a display-family process there as compute (rustdesk,
// or Xorg with a compute context) included. A correctness run's rule is a different one, wider on purpose
// (scripts/device_check.py, DISPLAY_FAMILY: Xorg, gnome-shell and rustdesk, of any type, may share the card). Matched
// on the executable's name exactly (GpuProcess::name). tests/conftest.py mirrors it as PROCESS_BASELINE.
inline constexpr std::array<std::string_view, 2> kBaselineProcesses{"Xorg", "gnome-shell"};

// A process on the card as NVML lists it. name: the last component of what nvmlSystemGetProcessName gives, the
// process's argv[0] without its arguments (measured, driver 580.196.11), so no path or command line is kept; nullopt
// when NVML cannot name it. graphics, compute: whether NVML lists it among the card's graphics or compute processes.
// used_memory_mib: the GPU memory it uses, nullopt when NVML gives no number.
struct GpuProcess {
  std::optional<std::string> name;
  bool graphics = false;
  bool compute = false;
  std::optional<unsigned long long> used_memory_mib;

  std::string type() const;  // "graphics", "compute" or "compute+graphics"
};

// The processes on the card at one moment, or, as why, the reason they could not be read.
struct ProcessList {
  std::optional<std::vector<GpuProcess>> processes;
  std::string why;
};

// The lists of a measured run: before its first timed launch and after its last.
struct ProcessLists {
  ProcessList before, after;
};

// Whether process is one of kBaselineProcesses: graphics only, and named exactly so.
bool in_baseline(const GpuProcess& process);

// Why the processes on the card make a measured run not comparable: a list that could not be read, or the processes
// outside kBaselineProcesses in either list (named with their type and memory, and when they were seen); empty when
// both lists were read and hold only baseline processes.
std::string processes_reason(const ProcessLists& lists);

// One reading of the card's state.
struct PowerSample {
  std::optional<int> pstate;  // 0 (P0, the highest) to 15; unset when NVML reports it unknown
  unsigned mem_clock_mhz = 0;
  unsigned core_clock_mhz = 0;  // NVML's SM clock
  bool counts = true;           // taken kNvmlRefresh or more after the reader opened (sample_counts)
};

// Whether a sample taken at `taken` by a reader opened at `opened` counts: kNvmlRefresh or more after it.
bool sample_counts(std::chrono::steady_clock::time_point opened, std::chrono::steady_clock::time_point taken);

// Whether a run whose lowest memory clock was min_mem_clock_mhz is comparable: at least ratio times the card's
// maximum memory clock (max_mem_clock_mhz > 0).
bool comparable(unsigned min_mem_clock_mhz, unsigned max_mem_clock_mhz, double ratio);

// One decision of measurement mode's lead-in (bk/driver.h), given its latest sample (none when the state cannot be
// read), the card's maximum memory clock, how long the lead-in has run and its timeout: unavailable without a sample;
// reached when the sample counts and has at least kMinMemClockRatio of the maximum memory clock; timed out once
// elapsed reaches the timeout; else go on (one more stretch of work).
enum class LeadInStep { Unavailable, Reached, TimedOut, GoOn };
LeadInStep lead_in_step(const std::optional<PowerSample>& now, std::optional<unsigned> max_mem_clock_mhz,
                        std::chrono::nanoseconds elapsed, std::chrono::nanoseconds timeout);

// What a timed run records (timing.json's "power_state" and "comparable").
struct PowerRecord {
  // Why the state at the timed launches is not known: it could not be read, a sample is missing, or a sample was taken
  // too soon to count; empty when every sample was read and counts.
  std::string reason;
  std::optional<unsigned> max_mem_clock_mhz, max_core_clock_mhz;
  double min_mem_clock_ratio = kMinMemClockRatio;
  int samples = 0;                    // read: before the first timed launch and after each timed launch
  int counted = 0;                    // of them, those that count (PowerSample::counts)
  std::optional<PowerSample> before;  // the first sample, as read, with whether it counts
  std::optional<PowerSample> after;   // the sample after the last timed launch, as read, with whether it counts
  std::optional<unsigned> mem_clock_mhz_min, mem_clock_mhz_max;    // over the samples that count
  std::optional<unsigned> core_clock_mhz_min, core_clock_mhz_max;  // over the samples that count
  // What measurement mode did (bk/driver.h): the lead-in's outcome ("reached", "timed out", "unavailable (<why>)",
  // or "off" when the mode is off), its length, the stretches of the backend's own work for the lead-in and between
  // launches (bk_vk), and the warm-up launches the lead-in added (bk_cuda); "off", 0, 0 and 0 with the mode off.
  std::string lead_in;
  double lead_in_ms = 0;
  int busy_stretches = 0;
  int64_t extra_warmup_launches = 0;
  // Measurement mode only: the processes on the card before the first timed launch and after the last (nullopt: not
  // read, or the mode is off), and processes_reason (empty: none, or the mode is off).
  std::optional<std::vector<GpuProcess>> processes_before, processes_after;
  std::string processes_reason;
  bool comparable = false;
};

// The record of a timed run from the samples read, in order (`timed` of them expected), the card's maximum clocks,
// the reason the reading stopped (empty: none) and, in measurement mode, the processes on the card (nullopt with the
// mode off). comparable: every sample was read and counts, the lowest memory clock is at least kMinMemClockRatio of
// the maximum, and, in measurement mode, processes_reason is empty.
PowerRecord power_record(const std::vector<PowerSample>& samples, size_t timed,
                         std::optional<unsigned> max_mem_clock_mhz, std::optional<unsigned> max_core_clock_mhz,
                         const std::string& reason, const std::optional<ProcessLists>& processes = std::nullopt);

// NVML with the handle of the card that uuid names, and the card's maximum clocks. It never throws: when the library
// cannot be loaded, the card is not found or a call fails, reason() says why and no sample is read after that.
class PowerReader {
 public:
  explicit PowerReader(const std::optional<DeviceUuid>& uuid);
  ~PowerReader();
  PowerReader(const PowerReader&) = delete;
  PowerReader& operator=(const PowerReader&) = delete;

  const std::string& reason() const { return reason_; }  // empty while the state can be read
  std::optional<unsigned> max_mem_clock_mhz() const { return max_mem_; }
  std::optional<unsigned> max_core_clock_mhz() const { return max_core_; }

  // The state now, or nothing (reason() then says why). About 1 us on driver 580.196.11 (measured). It counts when
  // taken kNvmlRefresh or more after the reader was made (sample_counts).
  std::optional<PowerSample> sample();

  // Whether a sample taken now would count.
  bool counting() const { return sample_counts(opened_, std::chrono::steady_clock::now()); }

  // The processes on the card now, the runner's own left out (nvmlDeviceGetComputeRunningProcesses_v3 and
  // nvmlDeviceGetGraphicsRunningProcesses_v3, by pid, and nvmlSystemGetProcessName): those of every user, as NVML lists
  // them; or why they cannot be read.
  ProcessList processes();

 private:
  struct Nvml;
  bool failed(int result, const char* call);

  std::unique_ptr<Nvml> nvml_;
  std::chrono::steady_clock::time_point opened_ = std::chrono::steady_clock::now();
  std::string reason_;
  std::optional<unsigned> max_mem_, max_core_;
};

// The lines of `info` about the card's state: "pstate: <n>", "max_mem_clock_mhz: <n>", "max_core_clock_mhz: <n>",
// each "unavailable (<reason>)" when it cannot be read.
void print_power_info(std::ostream& out, const std::optional<DeviceUuid>& uuid);

}  // namespace bk
