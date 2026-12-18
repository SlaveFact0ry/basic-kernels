// timing.json, the last file of a run (CONTEXT §7): written after every output, so that it marks a complete run.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "bk/power_state.h"

namespace bk {

// The specialization constants that one shader's pipeline was created with (bk_vk, --spec): each id with its value
// as JSON text (a number, true or false), in the order of the ids.
struct ShaderSpec {
  std::string shader;  // the shader's name, <name> of shaders/<name>.comp
  std::vector<std::pair<uint32_t, std::string>> values;
};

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
  // bk_vk only (--spec): the specialization constants that the run's pipelines were created with, written last as
  // the object "spec", {"<shader>": {"<id>": <value>, ...}, ...}; {} for a run that created no pipeline. Unset for
  // the other runners, whose timing.json has no "spec".
  std::optional<std::vector<ShaderSpec>> spec;
  // bk_cuda and bk_vk, a timed run only: whether measurement mode was on (--measure, bk/driver.h), written as
  // "measure", and the card's state before the first timed launch and after each one, written as "power_state" with
  // "comparable" next to it (bk/power_state.h). Unset for a run that times nothing.
  std::optional<bool> measure;
  std::optional<PowerRecord> power;
};

// Writes timing as JSON to path; a time that is not finite is an Error.
void write_timing_json(const std::filesystem::path& path, const Timing& timing);

}  // namespace bk
