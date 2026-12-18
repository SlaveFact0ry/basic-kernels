// The performance state of the card a run computes on: its pstate and its memory and SM clocks, read through NVML
// (the NVIDIA Management Library, libnvidia-ml.so.1 of the driver), loaded when the run starts. Only reading: no
// setting of the card is changed. A timed run records the state before its first timed launch and after each timed
// launch in timing.json's "power_state", and "comparable" says whether every sample had the memory clock of the
// reference state (kMinMemClockRatio). "comparable" qualifies the times only: no comparison of outputs depends on it.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace bk {

// The 16 bytes that name a GPU: CUDA's cudaDeviceProp::uuid and Vulkan's deviceUUID; NVML's UUID string is "GPU-"
// and the same bytes as 8-4-4-4-12 hexadecimal digits (measured with driver 580.196.11 for both APIs). Never printed.
using DeviceUuid = std::array<unsigned char, 16>;

// PROVISIONAL. A timed run is comparable when the memory clock of every sample is at least this fraction of the
// card's maximum memory clock: the state a CUDA process sits in, which counts as the reference. Basis, driver
// 580.196.11: the maximum memory clock is 9751 MHz (P0); a CUDA process sits at P2 with 9501 MHz under any load
// (0.974 of it), and the Vulkan runner's P3 has 5001 MHz (0.51). Reproduce the two figures with
// `nvidia-smi --query-gpu=clocks.max.memory --format=csv` and, while
// `bk_cuda run op00_saxpy --variant naive --case cases/op00_saxpy/n4x --out <dir> --iters 3000` runs,
// `nvidia-smi --query-gpu=pstate,clocks.mem --format=csv -lms 200` (or the run's own power_state).
inline constexpr double kMinMemClockRatio = 0.97;

// PROVISIONAL. How long after the reader opened a sample is taken to show the state since the run began. Basis,
// driver 580.196.11: NVML's readings change on a grid of about 0.5 s (polled every 1 ms), and the card's state changes
// with the run's first work on it, so a reading can show the idle state from before the run for more than one grid
// step: a bk_cuda run that started on an idle card read P8 (405 MHz) at its first timed launch while its kernels ran
// at the reference state; NVML's first change came 0.28 to 0.60 s after the process started, and with 0.6 s here one
// 10 s run still counted a 405 MHz reading. Two grid steps.
inline constexpr std::chrono::milliseconds kNvmlRefresh{1000};

// One reading of the card's state.
struct PowerSample {
  std::optional<int> pstate;  // 0 (P0, the highest) to 15; unset when NVML reports it unknown
  unsigned mem_clock_mhz = 0;
  unsigned core_clock_mhz = 0;  // NVML's SM clock
  bool counts = true;           // taken kNvmlRefresh or more after the reader opened (PowerReader::sample)
};

// Whether a run whose lowest memory clock was min_mem_clock_mhz is comparable: at least ratio times the card's
// maximum memory clock (max_mem_clock_mhz > 0).
bool comparable(unsigned min_mem_clock_mhz, unsigned max_mem_clock_mhz, double ratio);

// What a timed run records (timing.json's "power_state" and "comparable").
struct PowerRecord {
  std::string reason;  // why the state was not read, or not every sample; empty when every sample was read
  std::optional<unsigned> max_mem_clock_mhz, max_core_clock_mhz;
  double min_mem_clock_ratio = kMinMemClockRatio;
  // The samples read: before the first timed launch, after each timed launch, and, when none of those counts (a run
  // shorter than kNvmlRefresh), one more after the last launch once it can count (settle_ms its wait).
  int samples = 0;
  int counted = 0;                    // of them, those that count (PowerSample::counts)
  std::optional<PowerSample> before;  // the first sample, counted or not
  std::optional<PowerSample> after;   // the sample after the last timed launch, counted or not
  std::optional<unsigned> mem_clock_mhz_min, mem_clock_mhz_max;  // over the samples that count
  double lead_in_ms = 0;  // the lead-in before the first timed launch (bk/driver.h), 0 without one
  double settle_ms = 0;   // the wait after the last launch for a sample that counts, 0 without one
  bool comparable = false;
};

// The record of a timed run from the samples read, in order: `timed` of them expected before and after the timed
// launches, then possibly the one sample after the last launch; the card's maximum clocks; and the reason the reading
// stopped (empty: none). comparable: every timed sample was read, at least one sample counts, and the lowest memory
// clock of those that count is at least kMinMemClockRatio of the maximum.
PowerRecord power_record(const std::vector<PowerSample>& samples, size_t timed,
                         std::optional<unsigned> max_mem_clock_mhz, std::optional<unsigned> max_core_clock_mhz,
                         const std::string& reason);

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
  // taken kNvmlRefresh or more after the reader was made.
  std::optional<PowerSample> sample();

  // When a sample starts to count (the reader's making plus kNvmlRefresh).
  std::chrono::steady_clock::time_point counts_from() const { return opened_ + kNvmlRefresh; }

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
