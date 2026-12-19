#include "bk/power_state.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdio>

#ifdef BK_NVML_H
#include <nvml.h>
#endif

namespace bk {

bool comparable(unsigned min_mem_clock_mhz, unsigned max_mem_clock_mhz, double ratio) {
  return max_mem_clock_mhz > 0 && static_cast<double>(min_mem_clock_mhz) >= ratio * max_mem_clock_mhz;
}

LeadInStep lead_in_step(const std::optional<PowerSample>& now, std::optional<unsigned> max_mem_clock_mhz,
                        std::chrono::nanoseconds elapsed, std::chrono::nanoseconds timeout) {
  if (!now) return LeadInStep::Unavailable;
  if (now->counts && max_mem_clock_mhz && comparable(now->mem_clock_mhz, *max_mem_clock_mhz, kMinMemClockRatio)) {
    return LeadInStep::Reached;
  }
  return elapsed >= timeout ? LeadInStep::TimedOut : LeadInStep::GoOn;
}

bool sample_counts(std::chrono::steady_clock::time_point opened, std::chrono::steady_clock::time_point taken) {
  return taken - opened >= kNvmlRefresh;
}

PowerRecord power_record(const std::vector<PowerSample>& samples, size_t timed,
                         std::optional<unsigned> max_mem_clock_mhz, std::optional<unsigned> max_core_clock_mhz,
                         const std::string& reason) {
  PowerRecord record;
  record.max_mem_clock_mhz = max_mem_clock_mhz;
  record.max_core_clock_mhz = max_core_clock_mhz;
  record.samples = static_cast<int>(samples.size());
  if (!samples.empty()) record.before = samples.front();
  if (samples.size() == timed) record.after = samples.back();
  const auto widen = [](std::optional<unsigned>& low, std::optional<unsigned>& high, unsigned value) {
    low = std::min(low.value_or(value), value);
    high = std::max(high.value_or(value), value);
  };
  for (const PowerSample& sample : samples) {
    if (!sample.counts) continue;
    ++record.counted;
    widen(record.mem_clock_mhz_min, record.mem_clock_mhz_max, sample.mem_clock_mhz);
    widen(record.core_clock_mhz_min, record.core_clock_mhz_max, sample.core_clock_mhz);
  }
  record.reason = reason;
  if (record.reason.empty() && samples.size() < timed) {
    record.reason = std::to_string(samples.size()) + " of " + std::to_string(timed) + " samples read";
  } else if (record.reason.empty() && record.counted < record.samples) {
    record.reason =
        "the state at the timed launches was not observed: " + std::to_string(record.samples - record.counted) +
        " of " + std::to_string(record.samples) + " samples were taken within " + std::to_string(kNvmlRefresh.count()) +
        " ms of the reader's opening, when NVML can still report the state from before the run";
  }
  record.comparable = record.reason.empty() && max_mem_clock_mhz && record.counted > 0 &&
                      comparable(*record.mem_clock_mhz_min, *max_mem_clock_mhz, record.min_mem_clock_ratio);
  return record;
}

#ifdef BK_NVML_H

struct PowerReader::Nvml {
  void* library = nullptr;
  bool initialized = false;
  nvmlDevice_t device = nullptr;
  // The functions of nvml.h that the reader calls, looked up in the library by their exported names.
  decltype(&nvmlInit_v2) init = nullptr;
  decltype(&nvmlShutdown) shutdown = nullptr;
  decltype(&nvmlErrorString) error_string = nullptr;
  decltype(&nvmlDeviceGetHandleByUUID) by_uuid = nullptr;
  decltype(&nvmlDeviceGetPerformanceState) pstate = nullptr;
  decltype(&nvmlDeviceGetClockInfo) clock = nullptr;
  decltype(&nvmlDeviceGetMaxClockInfo) max_clock = nullptr;
};

namespace {

template <typename Function>
bool find(void* library, const char* name, Function& function) {
  function = reinterpret_cast<Function>(dlsym(library, name));
  return function != nullptr;
}

// NVML's form of a UUID: "GPU-" and the 16 bytes as 8-4-4-4-12 lowercase hexadecimal digits.
std::string nvml_uuid(const DeviceUuid& b) {
  std::array<char, 48> text{};
  std::snprintf(text.data(), text.size(), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
  return text.data();
}

}  // namespace

PowerReader::PowerReader(const std::optional<DeviceUuid>& uuid) : nvml_(std::make_unique<Nvml>()) {
  if (!uuid) {
    reason_ = "the runner does not name its card";
    return;
  }
  Nvml& n = *nvml_;
  n.library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (n.library == nullptr) {
    reason_ = std::string("NVML (libnvidia-ml.so.1, part of the NVIDIA driver) cannot be loaded: ") + dlerror();
    return;
  }
  if (!(find(n.library, "nvmlInit_v2", n.init) && find(n.library, "nvmlShutdown", n.shutdown) &&
        find(n.library, "nvmlErrorString", n.error_string) && find(n.library, "nvmlDeviceGetHandleByUUID", n.by_uuid) &&
        find(n.library, "nvmlDeviceGetPerformanceState", n.pstate) &&
        find(n.library, "nvmlDeviceGetClockInfo", n.clock) &&
        find(n.library, "nvmlDeviceGetMaxClockInfo", n.max_clock))) {
    reason_ = "libnvidia-ml.so.1 lacks a function the reader calls";
    return;
  }
  if (failed(n.init(), "nvmlInit_v2")) return;
  n.initialized = true;
  // The handle of the card the runner computes on, by its UUID; never written anywhere.
  if (failed(n.by_uuid(nvml_uuid(*uuid).c_str(), &n.device), "nvmlDeviceGetHandleByUUID of the runner's card")) {
    return;
  }
  unsigned mem = 0, core = 0;
  if (failed(n.max_clock(n.device, NVML_CLOCK_MEM, &mem), "nvmlDeviceGetMaxClockInfo (memory)")) return;
  if (failed(n.max_clock(n.device, NVML_CLOCK_SM, &core), "nvmlDeviceGetMaxClockInfo (SM)")) return;
  max_mem_ = mem;
  max_core_ = core;
}

PowerReader::~PowerReader() {
  if (nvml_->initialized) nvml_->shutdown();
  if (nvml_->library != nullptr) dlclose(nvml_->library);
}

bool PowerReader::failed(int result, const char* call) {
  if (result == NVML_SUCCESS) return false;
  reason_ = std::string(call) + ": " + nvml_->error_string(static_cast<nvmlReturn_t>(result));
  return true;
}

std::optional<PowerSample> PowerReader::sample() {
  if (!reason_.empty()) return std::nullopt;
  Nvml& n = *nvml_;
  nvmlPstates_t pstate = NVML_PSTATE_UNKNOWN;
  PowerSample sample;
  if (failed(n.pstate(n.device, &pstate), "nvmlDeviceGetPerformanceState") ||
      failed(n.clock(n.device, NVML_CLOCK_MEM, &sample.mem_clock_mhz), "nvmlDeviceGetClockInfo (memory)") ||
      failed(n.clock(n.device, NVML_CLOCK_SM, &sample.core_clock_mhz), "nvmlDeviceGetClockInfo (SM)")) {
    return std::nullopt;
  }
  if (pstate >= NVML_PSTATE_0 && pstate <= NVML_PSTATE_15) sample.pstate = static_cast<int>(pstate);
  sample.counts = counting();
  return sample;
}

#else  // built without nvml.h: the state is never read

struct PowerReader::Nvml {};

PowerReader::PowerReader(const std::optional<DeviceUuid>&) : nvml_(std::make_unique<Nvml>()) {
  reason_ = "this runner was built without nvml.h (the CUDA toolkit's), so it reads no state of the card";
}

PowerReader::~PowerReader() = default;

bool PowerReader::failed(int, const char*) { return true; }

std::optional<PowerSample> PowerReader::sample() { return std::nullopt; }

#endif

void print_power_info(std::ostream& out, const std::optional<DeviceUuid>& uuid) {
  PowerReader reader(uuid);
  const std::optional<PowerSample> now = reader.sample();
  const std::string unavailable = "unavailable (" + reader.reason() + ")";
  const auto value = [&](const std::optional<unsigned>& number) {
    return number ? std::to_string(*number) : unavailable;
  };
  out << "pstate: " << (now ? (now->pstate ? std::to_string(*now->pstate) : std::string("unknown")) : unavailable)
      << "\n"
      << "max_mem_clock_mhz: " << value(reader.max_mem_clock_mhz()) << "\n"
      << "max_core_clock_mhz: " << value(reader.max_core_clock_mhz()) << "\n";
}

}  // namespace bk
