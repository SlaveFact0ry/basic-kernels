// timing.json, the last file of a run (CONTEXT §7): written after every output, so that it marks a complete run.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace bk {

// The keys of CONTEXT §7, in its order. A run without an iteration loop (passthrough, zeros) or without the op body
// (--selftest skip-op) measures nothing: timer "none", iters_ms [], median_ms and host_wall_ms null. A timed run
// names the backend's device timer ("cudaEvent"), gives one device time per timed iteration, their median, and the
// median of the host wall-clock times of the iterations.
struct Timing {
  std::string backend;
  std::string op;
  std::string variant;
  std::string case_name;  // the manifest's "case"
  std::string timer = "none";
  int warmup = 0;
  std::vector<double> iters_ms;
  std::optional<double> median_ms;
  std::optional<double> host_wall_ms;
};

// Writes timing as JSON to path; a time that is not finite is an Error.
void write_timing_json(const std::filesystem::path& path, const Timing& timing);

}  // namespace bk
