#include "launch_checks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#include "bk/error.h"
#include "bk/guard.h"

namespace bk {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

uint32_t bits_at(const std::vector<std::byte>& bytes, size_t element) {
  uint32_t bits = 0;
  std::memcpy(&bits, bytes.data() + element * kElementBytes, sizeof bits);
  return bits;
}

float float_at(const std::vector<std::byte>& bytes, size_t element) {
  float value = 0;
  std::memcpy(&value, bytes.data() + element * kElementBytes, sizeof value);
  return value;
}

// A float32 element as its bits and its value, e.g. "0x3f800000 (1)".
std::string value_text(uint32_t bits) {
  float value = 0;
  std::memcpy(&value, &bits, sizeof value);
  std::array<char, 48> text{};
  std::snprintf(text.data(), text.size(), "0x%08x (%.9g)", static_cast<unsigned>(bits), static_cast<double>(value));
  return text.data();
}

// An element of an input of dtype as its bits and its value: "0x3f800000 (1)" for float32, "0x00000005 (5)" for
// int32.
std::string element_text(Dtype dtype, uint32_t bits) {
  if (dtype == Dtype::F32) return value_text(bits);
  std::array<char, 40> text{};
  std::snprintf(text.data(), text.size(), "0x%08x (%d)", static_cast<unsigned>(bits),
                static_cast<int>(static_cast<int32_t>(bits)));
  return text.data();
}

// The index in shape, C order, of the element at flat position `flat`, e.g. "[0, 3, 1]".
std::string index_text(const Shape& shape, int64_t flat) {
  Shape index(shape.size());
  for (size_t dimension = shape.size(); dimension-- > 0;) {
    index[dimension] = flat % shape[dimension];
    flat /= shape[dimension];
  }
  return shape_text(index);
}

HostTensor tensor_of(const Shape& shape, const std::vector<float>& values) {
  HostTensor tensor{Dtype::F32, shape, std::vector<std::byte>(values.size() * kElementBytes)};
  std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
  return tensor;
}

}  // namespace

LaunchChecks::LaunchChecks(const Case& case_, const Variant& variant)
    : case_(case_), what_(variant.op + " " + variant.variant), deterministic_(variant.deterministic) {
  for (const ExpectedEntry& entry : case_.expected()) last_.push_back(HostTensor{Dtype::F32, entry.shape, {}});
  if (!deterministic_) {
    min_.resize(last_.size());
    max_.resize(last_.size());
  }
}

void LaunchChecks::after_launch(Iterations& device, int64_t launch) {
  check_guards(device, "launch " + std::to_string(launch));
  for (size_t index = 0; index < last_.size(); ++index) {
    download(device, index);
    if (!deterministic_) {
      update_envelope(index, launch == 1);
    } else if (launch == 1) {
      first_.push_back(last_[index]);
    } else {
      check_identical(index, launch);
    }
  }
  launched_ = true;
}

void LaunchChecks::after_reset(Iterations& device) {
  check_guards(device, "after the last reset (--selftest skip-op runs no launch)");
  for (size_t index = 0; index < last_.size(); ++index) download(device, index);
}

RunOutputs LaunchChecks::take() {
  RunOutputs outputs;
  outputs.last = std::move(last_);
  if (!deterministic_ && launched_) {
    for (size_t index = 0; index < min_.size(); ++index) {
      outputs.min.push_back(tensor_of(outputs.last[index].shape, min_[index]));
      outputs.max.push_back(tensor_of(outputs.last[index].shape, max_[index]));
    }
  }
  return outputs;
}

void LaunchChecks::check_inputs(Iterations& device, const std::vector<HostTensor>& inputs,
                                const std::string& when) const {
  std::vector<std::byte> now;
  for (size_t index = 0; index < inputs.size(); ++index) {
    const InputEntry& entry = case_.inputs()[index];
    if (case_.in_place(entry.name)) continue;  // written on purpose: the comparison of its output judges it
    const HostTensor& uploaded = inputs[index];
    device.download_input(index, now);
    if (now.size() != uploaded.data.size()) {
      throw Error(what_ + ": input " + quote(entry.name) + " was downloaded as " + std::to_string(now.size()) +
                  " bytes, not " + std::to_string(uploaded.data.size()));
    }
    if (now.empty() || std::memcmp(now.data(), uploaded.data.data(), now.size()) == 0) {
      const std::string padding = device.input_padding_problem(index);
      if (!padding.empty()) throw Error(what_ + ": " + when + ": input " + quote(entry.name) + " " + padding);
      continue;
    }
    size_t element = 0;
    while (bits_at(uploaded.data, element) == bits_at(now, element)) ++element;
    throw Error(what_ + ": " + when + ": input " + quote(entry.name) +
                " differs from its uploaded values, but only an in-place tensor (one in the manifest's inputs and "
                "expected) may be written: first at element " +
                index_text(uploaded.shape, static_cast<int64_t>(element)) + " (flat index " + std::to_string(element) +
                "), " + element_text(uploaded.dtype, bits_at(now, element)) + " now, " +
                element_text(uploaded.dtype, bits_at(uploaded.data, element)) + " uploaded");
  }
}

void LaunchChecks::check_guards(Iterations& device, const std::string& when) const {
  for (const GuardRegions& regions : device.guards()) {
    const std::string problem = guard_problem(regions);
    if (!problem.empty()) throw Error(what_ + ": " + when + ": " + problem);
  }
}

void LaunchChecks::download(Iterations& device, size_t index) {
  HostTensor& output = last_[index];
  device.download(index, output.data);
  const size_t bytes = static_cast<size_t>(element_count(output.shape)) * kElementBytes;
  if (output.data.size() != bytes) {
    throw Error(what_ + ": output " + quote(case_.expected()[index].name) + " was downloaded as " +
                std::to_string(output.data.size()) + " bytes, not " + std::to_string(bytes));
  }
}

void LaunchChecks::check_identical(size_t index, int64_t launch) const {
  const std::vector<std::byte>& first = first_[index].data;
  const std::vector<std::byte>& now = last_[index].data;
  if (std::memcmp(first.data(), now.data(), now.size()) == 0) return;
  size_t element = 0;
  while (bits_at(first, element) == bits_at(now, element)) ++element;
  const std::string after = std::to_string(launch);
  throw Error(what_ + ": launch " + after + ": output " + quote(case_.expected()[index].name) +
              " differs from launch 1, but the variant is registered deterministic: first at element " +
              index_text(last_[index].shape, static_cast<int64_t>(element)) + " (flat index " +
              std::to_string(element) + "), " + value_text(bits_at(now, element)) + " after launch " + after + ", " +
              value_text(bits_at(first, element)) + " after launch 1");
}

// The envelope of a nondeterministic kernel's output: per element the minimum and the maximum of its value over every
// launch, warm-up launches included. A kernel's tolerance (tests/tolerances.py) is an isclose bound, EQUAL included:
// it accepts, per element, the interval of values |a - e| <= bound around the expected one, so "every launch within
// the bound" holds exactly when the minimum and the maximum are, and the tests judge <name>.min.npy and
// <name>.max.npy with the output's own tolerance. That holds for interval bounds only, not for a bitwise comparison:
// launches that alternate +0.0 and -0.0 leave no trace in the minimum and the maximum. No kernel output is judged
// bitwise (EXACT is passthrough's alone). A value that is not finite has no place in the order, and the comparison
// fails it whatever its launch: an element that is NaN or infinite after any launch is NaN in both, for every later
// launch too.
void LaunchChecks::update_envelope(size_t index, bool first) {
  const std::vector<std::byte>& now = last_[index].data;
  const size_t count = now.size() / kElementBytes;
  std::vector<float>& low = min_[index];
  std::vector<float>& high = max_[index];
  if (first) {
    low.resize(count);
    high.resize(count);
  }
  for (size_t element = 0; element < count; ++element) {
    const float value = float_at(now, element);
    if (!std::isfinite(value) || (!first && std::isnan(low[element]))) {
      low[element] = high[element] = kNaN;
    } else if (first) {
      low[element] = high[element] = value;
    } else {
      low[element] = std::min(low[element], value);
      high[element] = std::max(high[element], value);
    }
  }
}

}  // namespace bk
