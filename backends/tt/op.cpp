#include "op.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "bk/error.h"

namespace bk::tt {
namespace {

bool is_fidelity(MathFidelity fidelity) {
  return fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2 || fidelity == MathFidelity::HiFi3 ||
         fidelity == MathFidelity::HiFi4;
}

bool is_float_format(DataFormat format) { return format == DataFormat::Float32 || format == DataFormat::Float16_b; }

std::string joined(const std::vector<std::string>& problems) {
  std::string text;
  for (const std::string& problem : problems) text += (text.empty() ? "" : "; ") + problem;
  return text;
}

const DataFormat* own_format(const VariantInfo& info, std::string_view tensor) {
  for (const TensorFormat& entry : info.formats) {
    if (entry.tensor == tensor) return &entry.format;
  }
  return nullptr;
}

// The first tensor that .formats gives format, or nullptr.
const TensorFormat* given(const VariantInfo& info, DataFormat format) {
  const auto found = std::find_if(info.formats.begin(), info.formats.end(),
                                  [format](const TensorFormat& entry) { return entry.format == format; });
  return found == info.formats.end() ? nullptr : &*found;
}

constexpr std::string_view kPrecisionRule =
    " (the precision `list` shows: \"bf16\" when any tensor of the variant is Float16_b, \"fp32\" otherwise)";

// .precision against the formats, as far as they are known without a case (op.h, VariantInfo): "bf16" when .formats
// gives a tensor Float16_b, or when .format is Float16_b and .formats gives none Float32 (every float32 tensor is then
// Float16_b); "fp32" when .format is Float32 and .formats gives none Float16_b; otherwise one of the two, which the
// case decides (case_problems). Empty when it fits, or when .precision or .format has a problem of its own.
std::string precision_problem(const VariantInfo& info) {
  if (!is_name(info.precision) || !info.format || !is_float_format(*info.format)) return "";
  const std::string precision = "\"" + std::string(info.precision) + "\"";
  std::string_view wanted;
  std::string because;
  if (const TensorFormat* bf16 = given(info, DataFormat::Float16_b)) {
    wanted = "bf16", because = ".formats gives " + std::string(bf16->tensor) + " Float16_b";
  } else if (*info.format == DataFormat::Float32) {
    wanted = "fp32", because = "no tensor is Float16_b (.format Float32, and .formats gives none)";
  } else if (given(info, DataFormat::Float32) == nullptr) {
    wanted = "bf16", because = "every float32 tensor is Float16_b (.format Float16_b, and .formats gives none Float32)";
  } else if (info.precision != "bf16" && info.precision != "fp32") {
    return ".precision is " + precision + ", not \"bf16\" or \"fp32\"" + std::string(kPrecisionRule);
  }
  if (wanted.empty() || info.precision == wanted) return "";
  return ".precision is " + precision + ", not \"" + std::string(wanted) + "\": " + because +
         std::string(kPrecisionRule);
}

// The problems of the TT fields and of build that need no case (op.h, VariantInfo).
std::vector<std::string> problems_of(Build build, const VariantInfo& info) {
  std::vector<std::string> problems;
  if (build == nullptr)
    problems.push_back("the build function is missing (the host function that builds the programs)");
  if (!info.math_fidelity) {
    problems.push_back(
        ".math_fidelity is missing (LoFi, HiFi2, HiFi3 or HiFi4: the fidelity of the compute kernels, stated so that "
        "ComputeConfig's default is never taken without a word)");
  } else if (!is_fidelity(*info.math_fidelity)) {
    problems.push_back(".math_fidelity is " + fidelity_name(*info.math_fidelity) + ", not LoFi, HiFi2, HiFi3 or HiFi4");
  }
  if (!info.format) {
    problems.push_back(".format is missing (Float32 or Float16_b: the device format of the float32 tensors)");
  } else if (!is_float_format(*info.format)) {
    problems.push_back(".format is " + format_name(*info.format) +
                       ", not Float32 or Float16_b (the harness prepares the inputs of these two formats only)");
  }

  std::set<std::string_view> named;
  for (const TensorFormat& entry : info.formats) {
    if (!is_name(entry.tensor)) {
      problems.push_back(".formats: tensor name " + quote(entry.tensor) + " is not letters, digits and _");
    } else if (!named.insert(entry.tensor).second) {
      problems.push_back(".formats gives tensor " + std::string(entry.tensor) + " twice");
    }
    if (!is_float_format(entry.format) && entry.format != DataFormat::Int32) {
      problems.push_back(".formats gives " + quote(entry.tensor) + " the format " + format_name(entry.format) +
                         ", not Float32 or Float16_b (a float32 tensor) or Int32 (an int32 tensor)");
    }
  }

  if (const std::string problem = precision_problem(info); !problem.empty()) problems.push_back(problem);

  std::set<std::string_view> padded;
  for (const TensorPadding& entry : info.padding) {
    if (!is_name(entry.tensor)) {
      problems.push_back(".padding: tensor name " + quote(entry.tensor) + " is not letters, digits and _");
      continue;
    }
    if (!padded.insert(entry.tensor).second) {
      problems.push_back(".padding gives tensor " + std::string(entry.tensor) + " twice");
      continue;
    }
    const std::string what = ".padding of " + std::string(entry.tensor);
    if (std::isnan(entry.value)) {
      problems.push_back(what + " is NaN (a padding value is a number or an infinity)");
    } else if (const DataFormat* own = own_format(info, entry.tensor)) {
      if (!exact_in(entry.value, *own)) {
        problems.push_back(what + ", " + padding_text(entry.value) + ", is not exact in " + format_name(*own) +
                           ", the format .formats gives it");
      }
    } else if (info.format && is_float_format(*info.format) && !exact_in(entry.value, *info.format) &&
               !exact_in(entry.value, DataFormat::Int32)) {
      problems.push_back(what + ", " + padding_text(entry.value) + ", is exact neither in " +
                         format_name(*info.format) + " (.format, a float32 tensor's) nor in Int32 (an int32 tensor's)");
    }
  }
  return problems;
}

}  // namespace

Registration::Registration(std::string_view op, std::string_view variant, Build build, VariantInfo info,
                           std::string_view file, int line)
    : bk::Registration(op, variant, bk::VariantInfo{info.precision, info.deterministic}, file, line),
      build(build),
      fields(std::move(info)),
      problem_(joined(problems_of(build, fields))) {}

bool exact_in(double value, DataFormat format) {
  if (std::isnan(value)) return false;
  if (format == DataFormat::Int32) {
    return std::isfinite(value) && value == std::trunc(value) && value >= std::numeric_limits<int32_t>::min() &&
           value <= std::numeric_limits<int32_t>::max();
  }
  if (!is_float_format(format)) return false;
  if (std::isfinite(value) && std::fabs(value) > std::numeric_limits<float>::max()) return false;
  const float narrow = static_cast<float>(value);
  if (static_cast<double>(narrow) != value) return false;
  return format == DataFormat::Float32 || (std::bit_cast<uint32_t>(narrow) & 0xFFFFu) == 0;
}

std::string format_name(DataFormat format) {
  std::ostringstream text;
  try {
    text << format;  // the pinned TT-Metalium's name (tt_backend_api_types.hpp)
  } catch (const std::invalid_argument&) {
    return "DataFormat " + std::to_string(static_cast<unsigned>(format));
  }
  return text.str();
}

std::string fidelity_name(MathFidelity fidelity) {
  switch (fidelity) {
    case MathFidelity::LoFi:
      return "LoFi";
    case MathFidelity::HiFi2:
      return "HiFi2";
    case MathFidelity::HiFi3:
      return "HiFi3";
    case MathFidelity::HiFi4:
      return "HiFi4";
    case MathFidelity::Invalid:
      return "Invalid";
  }
  return "MathFidelity " + std::to_string(static_cast<unsigned>(fidelity));
}

std::string_view view_name(View view) { return view == View::Flat ? "flat" : "last_two"; }

std::string padding_text(double value) {
  char text[32];
  const auto [end, error] = std::to_chars(text, text + sizeof text, value);
  return error == std::errc() ? std::string(text, end) : "?";
}

DataFormat tensor_format(const VariantInfo& info, std::string_view tensor, Dtype dtype) {
  if (const DataFormat* own = own_format(info, tensor)) return *own;
  if (dtype == Dtype::I32) return DataFormat::Int32;
  return info.format.value_or(DataFormat::Invalid);
}

std::vector<std::string> case_problems(const VariantInfo& info, const Case& case_) {
  // Every tensor of the case and its dtype: the inputs, then the outputs that are not inputs (float32).
  std::vector<std::pair<std::string_view, Dtype>> tensors;
  for (const InputEntry& entry : case_.inputs()) tensors.emplace_back(entry.name, entry.dtype);
  for (const ExpectedEntry& entry : case_.expected()) {
    if (!case_.in_place(entry.name)) tensors.emplace_back(entry.name, Dtype::F32);
  }
  const auto find = [&tensors](std::string_view name) -> const Dtype* {
    for (const auto& [tensor, dtype] : tensors) {
      if (tensor == name) return &dtype;
    }
    return nullptr;
  };
  const std::string in_case = " in case " + case_.name();

  std::vector<std::string> problems;
  for (const TensorFormat& entry : info.formats) {
    const Dtype* dtype = find(entry.tensor);
    if (dtype == nullptr) {
      problems.push_back(".formats names " + std::string(entry.tensor) + ", not a tensor" + in_case);
    } else if ((*dtype == Dtype::I32) != (entry.format == DataFormat::Int32)) {
      problems.push_back(
          ".formats gives " + std::string(entry.tensor) + " the format " + format_name(entry.format) + ", but it is " +
          std::string(dtype_name(*dtype)) + in_case + " (" +
          (*dtype == Dtype::I32 ? "an int32 tensor is Int32)" : "a float32 tensor is Float32 or Float16_b)"));
    }
  }
  // .precision against the formats of the case's tensors: what only a case decides (precision_problem has checked
  // the rest), .format Float16_b with every float32 tensor of the case given Float32 by .formats.
  if (info.format && is_float_format(*info.format) && is_name(info.precision)) {
    const auto bf16 = std::find_if(tensors.begin(), tensors.end(), [&info](const auto& tensor) {
      return tensor_format(info, tensor.first, tensor.second) == DataFormat::Float16_b;
    });
    const std::string_view wanted = bf16 != tensors.end() ? "bf16" : "fp32";
    if (info.precision != wanted) {
      const std::string because =
          bf16 != tensors.end() ? "tensor " + std::string(bf16->first) + " is Float16_b" + in_case
                                : "no tensor is Float16_b" + in_case + " (.formats gives every float32 tensor Float32)";
      problems.push_back(".precision is \"" + std::string(info.precision) + "\", not \"" + std::string(wanted) +
                         "\": " + because + std::string(kPrecisionRule));
    }
  }
  for (const TensorPadding& entry : info.padding) {
    const auto input = std::find_if(case_.inputs().begin(), case_.inputs().end(),
                                    [&entry](const InputEntry& input) { return input.name == entry.tensor; });
    if (input == case_.inputs().end()) {
      problems.push_back(".padding names " + std::string(entry.tensor) + ", not an input" + in_case +
                         " (padding is written into inputs only)");
      continue;
    }
    const DataFormat format = tensor_format(info, entry.tensor, input->dtype);
    if (!exact_in(entry.value, format)) {
      problems.push_back(".padding of " + std::string(entry.tensor) + ", " + padding_text(entry.value) +
                         ", is not exact in " + format_name(format) + ", its format" + in_case);
    }
  }
  return problems;
}

}  // namespace bk::tt
