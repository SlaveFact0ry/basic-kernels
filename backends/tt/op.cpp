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

// Whether value is exactly a value of format: a float32 (an infinity included) for Float32, a bfloat16, a float32
// whose low 16 bits are 0, for Float16_b, an integer within int32's range for Int32; never NaN.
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
