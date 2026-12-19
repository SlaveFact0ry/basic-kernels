// The check of the guard rules (bk/guard.h), run by ctest as bk_guard_check: the markers, the regions as filled, and
// guard_problem on regions chosen here: the 32-bit rule of bk_cuda and bk_vk (its messages as they are), and the
// widened one of bk_tt (16-bit elements, longer regions, a payload stored with padding). Exit 0 when every case holds;
// exit 1 naming each that does not. Opens no device.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "bk/error.h"
#include "bk/guard.h"

namespace {

int failures = 0;

void expect(bool holds, const std::string& what) {
  if (holds) return;
  std::fprintf(stderr, "bk_guard_check: %s\n", what.c_str());
  ++failures;
}

void expect_text(const std::string& got, const std::string& wanted, const std::string& what) {
  expect(got == wanted, what + ":\n  got    '" + got + "'\n  wanted '" + wanted + "'");
}

// Whether guard_problem throws an Error whose message contains part.
bool throws(const bk::GuardRegions& regions, const std::string& part) {
  try {
    bk::guard_problem(regions);
  } catch (const bk::Error& error) {
    return std::string(error.what()).find(part) != std::string::npos;
  }
  return false;
}

void set_element(std::vector<std::byte>& region, size_t element, size_t element_bytes, uint32_t value) {
  std::memcpy(region.data() + element * element_bytes, &value, element_bytes);  // little-endian: the low bytes
}

bk::GuardRegions regions32(uint32_t word) {
  return {.role = "output",
          .name = "out",
          .elements = 1000,
          .word = word,
          .before = bk::guard_region(word),
          .after = bk::guard_region(word)};
}

bk::GuardRegions regions16(uint16_t word) {
  return {.role = "output",
          .name = "out",
          .elements = 1000,
          .word = word,
          .before = bk::guard_region(word, 2, 8192),
          .after = bk::guard_region(word, 2, 8192),
          .element_bytes = 2,
          .guard_elements = 8192,
          .stored_elements = 1024};
}

}  // namespace

int main() {
  // The markers.
  expect(bk::guard_word(0) == 0x7fc5a000u && bk::guard_word(1) == 0x7fc5a001u && bk::guard_word(4096) == 0x7fc5a000u,
         "guard_word is 0x7fc5a000 + index % 4096");
  expect(bk::guard_word16(0) == 0x7fc6 && bk::guard_word16(55) == 0x7ffd && bk::guard_word16(56) == 0x7fc6,
         "guard_word16 is 0x7fc6 + index % 56");
  for (size_t index = 0; index < 56; ++index) {
    const uint16_t word = bk::guard_word16(index);
    const bool quiet_nan = (word & 0x7f80) == 0x7f80 && (word & 0x0040) != 0;
    expect(quiet_nan && word != 0x7fc0 && word != 0x7fc5 && word != 0x7fff && word != 0xffff && word != 0xffc0,
           "guard_word16(" + std::to_string(index) + ") is a quiet NaN other than the excluded ones");
  }

  // The regions as filled.
  const std::vector<std::byte> region32 = bk::guard_region(0x7fc5a001u);
  expect(region32.size() == bk::kGuardBytes && std::memcmp(region32.data(), "\x01\xa0\xc5\x7f", 4) == 0,
         "guard_region(word) is kGuardBytes of the word, little-endian");
  const std::vector<std::byte> region16 = bk::guard_region(0x7fc7, 2, 8192);
  expect(region16.size() == 16384 && std::memcmp(region16.data() + 16382, "\xc7\x7f", 2) == 0,
         "guard_region(word, 2, 8192) is 8192 elements of the 16-bit word, little-endian");

  // The 32-bit rule: intact, a write after the end, a write before the start (the message of bk/guard.h).
  bk::GuardRegions intact = regions32(0x7fc5a001u);
  expect_text(bk::guard_problem(intact), "", "intact 32-bit guards");
  bk::GuardRegions after = regions32(0x7fc5a001u);
  set_element(after.after, 0, 4, 0);
  expect_text(bk::guard_problem(after),
              "the guard after the end of output 'out' (1000 elements) changed, a write out of range (of this "
              "buffer, or a far one of a neighbouring buffer): index 1000 holds 0x00000000, not the marker 0x7fc5a001; "
              "1 of its 4096 elements changed",
              "a 32-bit write one past the end");
  bk::GuardRegions before = regions32(0x7fc5a001u);
  set_element(before.before, 4095, 4, 0x3f800000u);
  set_element(before.before, 10, 4, 0);
  expect_text(bk::guard_problem(before),
              "the guard before the start of output 'out' (1000 elements) changed, a write out of range (of this "
              "buffer, or a far one of a neighbouring buffer): index -1 holds 0x3f800000, not the marker 0x7fc5a001; "
              "2 of its 4096 elements changed",
              "32-bit writes before the start");

  // The widened rule: 16-bit elements, regions of 8192, a payload of 1000 elements stored as 1024.
  expect_text(bk::guard_problem(regions16(0x7fc7)), "", "intact 16-bit guards");
  bk::GuardRegions after16 = regions16(0x7fc7);
  set_element(after16.after, 0, 2, 0);
  set_element(after16.after, 8191, 2, 0x7fc6);
  expect_text(bk::guard_problem(after16),
              "the guard after the end of output 'out' (1000 elements, stored as 1024) changed, a write out of "
              "range (of this buffer, or a far one of a neighbouring buffer): index 1024 holds 0x0000, not the "
              "marker 0x7fc7; 2 of its 8192 elements changed",
              "16-bit writes after the end (one of another buffer's marker)");
  bk::GuardRegions before16 = regions16(0x7fc7);
  set_element(before16.before, 8191 - 5, 2, 0x3f80);
  expect_text(bk::guard_problem(before16),
              "the guard before the start of output 'out' (1000 elements, stored as 1024) changed, a write out of "
              "range (of this buffer, or a far one of a neighbouring buffer): index -6 holds 0x3f80, not the marker "
              "0x7fc7; 1 of its 8192 elements changed",
              "a 16-bit write before the start");

  // Regions guard_problem refuses.
  bk::GuardRegions short_region = regions32(0x7fc5a001u);
  short_region.after.resize(100);
  expect(throws(short_region, "was downloaded as 100 bytes, not 16384"), "a region of the wrong size is an Error");
  bk::GuardRegions odd = regions32(0x7fc5a001u);
  odd.element_bytes = 3;
  expect(throws(odd, "elements of 3 bytes, not 2 or 4"), "an element size of 3 is an Error");
  bk::GuardRegions few = regions16(0x7fc7);
  few.guard_elements = 100;
  expect(throws(few, "have 100 elements, fewer than 4096"), "regions shorter than kGuardElements are an Error");

  if (failures == 0) std::printf("bk_guard_check: every case holds\n");
  return failures == 0 ? 0 : 1;
}
