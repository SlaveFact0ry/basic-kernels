#include "bk/guard.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <optional>

#include "bk/error.h"

namespace bk {
namespace {

constexpr uint32_t kGuardBase = 0x7fc5a000u;  // exponent all ones, quiet bit set: a quiet NaN
constexpr size_t kGuardIndices = 4096;        // the indices kGuardBase leaves in its low bits

uint32_t word_at(const std::vector<std::byte>& region, size_t element) {
  uint32_t word = 0;
  std::memcpy(&word, region.data() + element * kElementBytes, sizeof word);
  return word;
}

std::string hex(uint32_t word) {
  std::array<char, 11> text{};
  std::snprintf(text.data(), text.size(), "0x%08x", static_cast<unsigned>(word));
  return text.data();
}

}  // namespace

uint32_t guard_word(size_t index) { return kGuardBase + static_cast<uint32_t>(index % kGuardIndices); }

std::vector<std::byte> guard_region(uint32_t word) {
  std::vector<std::byte> region(kGuardBytes);
  for (size_t element = 0; element < kGuardElements; ++element) {
    std::memcpy(region.data() + element * kElementBytes, &word, sizeof word);
  }
  return region;
}

std::string guard_problem(const GuardRegions& regions) {
  for (const bool after : {false, true}) {
    const std::vector<std::byte>& region = after ? regions.after : regions.before;
    if (region.size() != kGuardBytes) {
      throw Error("the guard " + std::string(after ? "after " : "before ") + regions.role + " " + quote(regions.name) +
                  " was downloaded as " + std::to_string(region.size()) + " bytes, not " + std::to_string(kGuardBytes));
    }
    // From the payload outwards: the guard after the end from its first element, the one before the start from its
    // last, so that the element named is the one nearest the payload.
    size_t changed = 0;
    std::optional<int64_t> nearest;
    uint32_t found = 0;
    for (size_t step = 0; step < kGuardElements; ++step) {
      const uint32_t word = word_at(region, after ? step : kGuardElements - 1 - step);
      if (word == regions.word) continue;
      ++changed;
      if (!nearest) {
        nearest = after ? regions.elements + static_cast<int64_t>(step) : -1 - static_cast<int64_t>(step);
        found = word;
      }
    }
    if (changed > 0) {
      return "the guard " + std::string(after ? "after the end of " : "before the start of ") + regions.role + " " +
             quote(regions.name) + " (" + std::to_string(regions.elements) +
             (regions.elements == 1 ? " element" : " elements") + ") changed, a write out of range: index " +
             std::to_string(*nearest) + " holds " + hex(found) + ", not the marker " + hex(regions.word) + "; " +
             std::to_string(changed) + " of its " + std::to_string(kGuardElements) + " elements changed";
    }
  }
  return {};
}

}  // namespace bk
