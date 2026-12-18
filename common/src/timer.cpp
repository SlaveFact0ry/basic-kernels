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
  const std::string text = "{\n  \"backend\": " + json_string(timing.backend) +              //
                           ",\n  \"op\": " + json_string(timing.op) +                        //
                           ",\n  \"variant\": " + json_string(timing.variant) +              //
                           ",\n  \"case\": " + json_string(timing.case_name) +               //
                           ",\n  \"timer\": " + json_string(timing.timer) +                  //
                           ",\n  \"warmup\": " + std::to_string(timing.warmup) +             //
                           ",\n  \"iters_ms\": " + iters +                                   //
                           ",\n  \"median_ms\": " + json_optional(timing.median_ms) +        //
                           ",\n  \"host_wall_ms\": " + json_optional(timing.host_wall_ms) +  //
                           spec + "\n}\n";
  write_file(path, {text});
}

}  // namespace bk
