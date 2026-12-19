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
constexpr uint16_t kGuardBase16 = 0x7fc6;     // bfloat16: exponent all ones, quiet bit set
constexpr size_t kGuardIndices16 = 56;        // 0x7fc6 to 0x7ffd

// The element of element_bytes bytes at index element of region, widened to 32 bits.
uint32_t word_at(const std::vector<std::byte>& region, size_t element, size_t element_bytes) {
  if (element_bytes == 2) {
    uint16_t half = 0;
    std::memcpy(&half, region.data() + element * 2, sizeof half);
    return half;
  }
  uint32_t word = 0;
  std::memcpy(&word, region.data() + element * kElementBytes, sizeof word);
  return word;
}

std::string hex(uint32_t word, size_t element_bytes) {
  std::array<char, 11> text{};
  std::snprintf(text.data(), text.size(), element_bytes == 2 ? "0x%04x" : "0x%08x", static_cast<unsigned>(word));
  return text.data();
}

}  // namespace

uint32_t guard_word(size_t index) { return kGuardBase + static_cast<uint32_t>(index % kGuardIndices); }

uint16_t guard_word16(size_t index) { return static_cast<uint16_t>(kGuardBase16 + index % kGuardIndices16); }

std::vector<std::byte> guard_region(uint32_t word) { return guard_region(word, kElementBytes, kGuardElements); }

std::vector<std::byte> guard_region(uint32_t word, size_t element_bytes, size_t elements) {
  if (element_bytes != 2 && element_bytes != kElementBytes) {
    throw Error("a guard's elements are 2 or 4 bytes, not " + std::to_string(element_bytes));
  }
  const auto half = static_cast<uint16_t>(word);
  std::vector<std::byte> region(elements * element_bytes);
  for (size_t element = 0; element < elements; ++element) {
    std::memcpy(region.data() + element * element_bytes, element_bytes == 2 ? static_cast<const void*>(&half) : &word,
                element_bytes);
  }
  return region;
}

std::string guard_problem(const GuardRegions& regions) {
  const size_t element_bytes = regions.element_bytes;
  const size_t elements = regions.guard_elements;
  if (element_bytes != 2 && element_bytes != kElementBytes) {
    throw Error("the guards of " + regions.role + " " + quote(regions.name) + " have elements of " +
                std::to_string(element_bytes) + " bytes, not 2 or 4");
  }
  if (elements < kGuardElements) {
    throw Error("the guards of " + regions.role + " " + quote(regions.name) + " have " + std::to_string(elements) +
                " elements, fewer than " + std::to_string(kGuardElements));
  }
  const int64_t stored = regions.stored_elements == 0 ? regions.elements : regions.stored_elements;
  for (const bool after : {false, true}) {
    const std::vector<std::byte>& region = after ? regions.after : regions.before;
    if (region.size() != elements * element_bytes) {
      throw Error("the guard " + std::string(after ? "after " : "before ") + regions.role + " " + quote(regions.name) +
                  " was downloaded as " + std::to_string(region.size()) + " bytes, not " +
                  std::to_string(elements * element_bytes));
    }
    // From the payload outwards: the guard after the end from its first element, the one before the start from its
    // last, so that the element named is the one nearest the payload.
    size_t changed = 0;
    std::optional<int64_t> nearest;
    uint32_t found = 0;
    for (size_t step = 0; step < elements; ++step) {
      const uint32_t word = word_at(region, after ? step : elements - 1 - step, element_bytes);
      if (word == regions.word) continue;
      ++changed;
      if (!nearest) {
        nearest = after ? stored + static_cast<int64_t>(step) : -1 - static_cast<int64_t>(step);
        found = word;
      }
    }
    if (changed > 0) {
      const std::string stored_text = regions.stored_elements == 0 || regions.stored_elements == regions.elements
                                          ? ""
                                          : ", stored as " + std::to_string(regions.stored_elements);
      return "the guard " + std::string(after ? "after the end of " : "before the start of ") + regions.role + " " +
             quote(regions.name) + " (" + std::to_string(regions.elements) +
             (regions.elements == 1 ? " element" : " elements") + stored_text +
             ") changed, a write out of range (of this buffer, or a far one of a neighbouring buffer): index " +
             std::to_string(*nearest) + " holds " + hex(found, element_bytes) + ", not the marker " +
             hex(regions.word, element_bytes) + "; " + std::to_string(changed) + " of its " + std::to_string(elements) +
             " elements changed";
    }
  }
  return {};
}

}  // namespace bk
