#include "bk/timer.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>

#include "bk/error.h"
#include "files.h"

namespace bk {
namespace {

// text as a JSON string. The texts are names and the manifest's "case", valid UTF-8 (the manifest reader checks).
std::string json_string(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      std::array<char, 7> escaped{};
      std::snprintf(escaped.data(), escaped.size(), "\\u%04x", static_cast<unsigned char>(c));
      out += escaped.data();
    } else {
      out += c;
    }
  }
  return out + "\"";
}

// A time in milliseconds, the shortest text that reads back as the same double.
std::string json_number(double value) {
  if (!std::isfinite(value)) throw Error("timing.json: a time that is not finite");
  std::array<char, 32> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), value);
  return std::string(text.data(), end);
}

std::string json_optional(const std::optional<double>& value) { return value ? json_number(*value) : "null"; }

std::string json_count(const std::optional<unsigned>& value) { return value ? std::to_string(*value) : "null"; }

std::string json_sample(const std::optional<PowerSample>& sample) {
  if (!sample) return "null";
  return "{\"pstate\": " + (sample->pstate ? std::to_string(*sample->pstate) : std::string("null")) +
         ", \"mem_clock_mhz\": " + std::to_string(sample->mem_clock_mhz) +
         ", \"core_clock_mhz\": " + std::to_string(sample->core_clock_mhz) +
         ", \"counted\": " + (sample->counts ? "true" : "false") + "}";
}

// timing.json's "power_state" and "comparable" (bk/power_state.h), each member on a line of its own.
// A list of processes on the card (power_state.h, GpuProcess): [{"name", "type", "used_memory_mib"}, ...], or null.
std::string json_processes(const std::optional<std::vector<GpuProcess>>& processes) {
  if (!processes) return "null";
  std::string text = "[";
  for (const GpuProcess& process : *processes) {
    text += std::string(text.size() > 1 ? ", " : "") +
            "{\"name\": " + (process.name ? json_string(*process.name) : std::string("null")) +
            ", \"type\": " + json_string(process.type()) + ", \"used_memory_mib\": " +
            (process.used_memory_mib ? std::to_string(*process.used_memory_mib) : std::string("null")) + "}";
  }
  return text + "]";
}

std::string json_power(const PowerRecord& power) {
  std::string text = ",\n  \"power_state\": {";
  const auto member = [&text](const char* key, const std::string& value) {
    text += std::string(text.back() == '{' ? "" : ",") + "\n    \"" + key + "\": " + value;
  };
  member("reason", power.reason.empty() ? std::string("null") : json_string(power.reason));
  member("max_mem_clock_mhz", json_count(power.max_mem_clock_mhz));
  member("max_core_clock_mhz", json_count(power.max_core_clock_mhz));
  member("min_mem_clock_ratio", json_number(power.min_mem_clock_ratio));
  member("samples", std::to_string(power.samples));
  member("counted", std::to_string(power.counted));
  member("before", json_sample(power.before));
  member("after", json_sample(power.after));
  member("mem_clock_mhz_min", json_count(power.mem_clock_mhz_min));
  member("mem_clock_mhz_max", json_count(power.mem_clock_mhz_max));
  member("core_clock_mhz_min", json_count(power.core_clock_mhz_min));
  member("core_clock_mhz_max", json_count(power.core_clock_mhz_max));
  member("lead_in", json_string(power.lead_in));
  member("lead_in_ms", json_number(power.lead_in_ms));
  member("busy_stretches", std::to_string(power.busy_stretches));
  member("extra_warmup_launches", std::to_string(power.extra_warmup_launches));
  member("processes_before", json_processes(power.processes_before));
  member("processes_after", json_processes(power.processes_after));
  member("processes_reason",
         power.processes_reason.empty() ? std::string("null") : json_string(power.processes_reason));
  return text + "\n  },\n  \"comparable\": " + (power.comparable ? "true" : "false");
}

}  // namespace

void write_timing_json(const std::filesystem::path& path, const Timing& timing) {
  std::string iters = "[";
  for (size_t i = 0; i < timing.iters_ms.size(); ++i) iters += (i > 0 ? ", " : "") + json_number(timing.iters_ms[i]);
  iters += "]";
  std::string spec;
  if (timing.spec) {
    spec = ",\n  \"spec\": {";
    for (size_t i = 0; i < timing.spec->size(); ++i) {
      const ShaderSpec& shader = (*timing.spec)[i];
      spec += (i > 0 ? ", " : "") + json_string(shader.shader) + ": {";
      for (size_t j = 0; j < shader.values.size(); ++j) {
        spec +=
            (j > 0 ? ", " : "") + json_string(std::to_string(shader.values[j].first)) + ": " + shader.values[j].second;
      }
      spec += "}";
    }
    spec += "}";
  }
  const std::string text =
      "{\n  \"backend\": " + json_string(timing.backend) +                                                           //
      ",\n  \"op\": " + json_string(timing.op) +                                                                     //
      ",\n  \"variant\": " + json_string(timing.variant) +                                                           //
      ",\n  \"case\": " + json_string(timing.case_name) +                                                            //
      ",\n  \"timer\": " + json_string(timing.timer) +                                                               //
      ",\n  \"warmup\": " + std::to_string(timing.warmup) +                                                          //
      ",\n  \"iters_ms\": " + iters +                                                                                //
      ",\n  \"median_ms\": " + json_optional(timing.median_ms) +                                                     //
      ",\n  \"host_wall_ms\": " + json_optional(timing.host_wall_ms) +                                               //
      (timing.measure ? std::string(",\n  \"measure\": ") + (*timing.measure ? "true" : "false") : std::string()) +  //
      (timing.power ? json_power(*timing.power) : std::string()) +                                                   //
      spec + "\n}\n";
  write_file(path, {text});
}

}  // namespace bk
