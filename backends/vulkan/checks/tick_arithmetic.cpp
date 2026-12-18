// The check of the timestamp arithmetic (vk/timer.h, ticks_to_ms), run by ctest as bk_vk_tick_arithmetic: the queue
// bk_vk runs on writes 64 valid bits at a period of 1 ns (`bk_vk info`), which would hide a mask or a period that
// the arithmetic ignored, so the cases here are of other devices' kinds: fewer valid bits, a counter that wraps around
// between the two timestamps, bits above the valid ones, a period that is not 1. Exit 0 when every case holds; exit 1
// naming each that does not. Opens no device.
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "vk/timer.h"

namespace {

struct Case {
  const char* what;
  uint64_t t0, t1;
  uint32_t valid_bits;
  double period_ns, ms;
};

const Case kCases[] = {
    {"64 valid bits, 1 ns", 1000, 3000, 64, 1.0, 0.002},
    {"64 valid bits, the counter wrapping around", ~uint64_t{0} - 9, 10, 64, 1.0, 20e-6},
    {"36 valid bits, the counter wrapping around", (uint64_t{1} << 36) - 100, 50, 36, 1.0, 150e-6},
    {"36 valid bits, bits above them in both", (uint64_t{5} << 36) | 1000, (uint64_t{9} << 36) | 3000, 36, 1.0, 0.002},
    {"32 valid bits, wrapping, garbage above", 0xABCD0000FFFFFFF0u, 0x1234000000000010u, 32, 1.0, 32e-6},
    {"a period of 52.08 ns", 0, 1'000'000, 64, 52.08, 52.08},
    {"48 valid bits and a period of 40 ns, wrapping", (uint64_t{1} << 48) - 5, 20, 48, 40.0, 1e-3},
    {"no tick", 777, 777, 64, 1.0, 0.0},
};

}  // namespace

int main() {
  int failed = 0;
  for (const Case& c : kCases) {
    const double ms = bk::vk::ticks_to_ms(c.t0, c.t1, c.valid_bits, c.period_ns);
    if (std::fabs(ms - c.ms) > 1e-12 * std::fmax(1.0, std::fabs(c.ms))) {
      std::printf("bk_vk_tick_arithmetic: %s: %.12g ms, not %.12g ms\n", c.what, ms, c.ms);
      ++failed;
    }
  }
  if (failed == 0) std::printf("bk_vk_tick_arithmetic: %zu cases hold\n", sizeof(kCases) / sizeof(kCases[0]));
  return failed == 0 ? 0 : 1;
}
