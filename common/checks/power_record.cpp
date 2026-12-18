// The check of the record of the card's state (bk/power_state.h, power_record and comparable), run by ctest as
// bk_power_record: samples of the reference state (P2, 9501 of 9751 MHz), one sample at a lower state in the middle
// of a run (before and after at P2: the run is not comparable), the threshold itself, cards with other maxima, samples
// that do not count (too soon after the reader opened) and the sample after a short run, a run whose samples stopped,
// and a state that could not be read. Exit 0 when every case holds; exit 1 naming each that does
// not. Opens no device.
#include <cstdio>
#include <string>
#include <vector>

#include "bk/power_state.h"

namespace {

using bk::PowerSample;

const PowerSample kP2{2, 9501, 1695}, kP3{3, 5001, 780}, kP0{0, 9751, 1860};

int failed = 0;

void expect(bool holds, const char* what) {
  if (holds) return;
  std::printf("bk_power_record: %s\n", what);
  ++failed;
}

}  // namespace

int main() {
  const auto all_p2 = bk::power_record({kP2, kP2, kP2}, 3, 9751, 2100, "");
  expect(all_p2.comparable && all_p2.reason.empty() && all_p2.samples == 3, "three P2 samples: comparable");
  expect(all_p2.before && all_p2.after && all_p2.after->mem_clock_mhz == 9501, "three P2 samples: before and after");
  expect(all_p2.mem_clock_mhz_min == 9501u && all_p2.mem_clock_mhz_max == 9501u, "three P2 samples: min and max");

  const auto dip = bk::power_record({kP2, kP3, kP0, kP2}, 4, 9751, 2100, "");
  expect(!dip.comparable, "a P3 sample between P2 samples: not comparable (every sample counts, not before and after)");
  expect(dip.mem_clock_mhz_min == 5001u && dip.mem_clock_mhz_max == 9751u, "a P3 sample: min 5001, max 9751");
  expect(dip.before->pstate == 2 && dip.after->pstate == 2, "a P3 sample: before and after are the first and last");

  // 0.97 x 9751 = 9458.47: 9459 is enough, 9458 is not.
  expect(bk::power_record({{1, 9459, 1}}, 1, 9751, 1, "").comparable, "9459 of 9751 MHz: comparable");
  expect(!bk::power_record({{1, 9458, 1}}, 1, 9751, 1, "").comparable, "9458 of 9751 MHz: not comparable");
  expect(!bk::comparable(9501, 0, bk::kMinMemClockRatio), "no maximum: not comparable");
  // Another card: the threshold follows its own maximum, not this card's figures.
  expect(bk::power_record({{2, 6800, 1}}, 1, 7000, 1, "").comparable, "6800 of 7000 MHz: comparable");
  expect(!bk::power_record({{2, 9600, 1}}, 1, 12000, 1, "").comparable, "9600 of 12000 MHz: not comparable");

  // A sample within kNvmlRefresh of the reader's opening (counts false) can be NVML's reading from before the run.
  PowerSample idle{8, 405, 210};
  idle.counts = false;
  const auto cold = bk::power_record({idle, kP2, kP2}, 3, 9751, 2100, "");
  expect(cold.comparable && cold.counted == 2 && cold.mem_clock_mhz_min == 9501u,
         "an idle reading that does not count, then P2: comparable, over the two that count");
  expect(cold.before->pstate == 8, "an idle reading that does not count: still shown as before");
  const auto settled = bk::power_record({idle, idle, kP2}, 2, 9751, 2100, "");
  expect(settled.comparable && settled.samples == 3 && settled.counted == 1 && settled.after->pstate == 8,
         "a short run: the sample after it counts; after is the last timed one");
  expect(!bk::power_record({idle, idle}, 2, 9751, 2100, "").comparable, "no sample counts: not comparable");
  PowerSample late_p3 = kP3;
  expect(!bk::power_record({idle, late_p3}, 2, 9751, 2100, "").comparable, "a P3 sample that counts: not comparable");

  const auto stopped = bk::power_record({kP2, kP2}, 3, 9751, 2100, "");
  expect(!stopped.comparable && stopped.reason == "2 of 3 samples read", "two of three samples: not comparable");
  expect(stopped.before && !stopped.after && stopped.samples == 2, "two of three samples: before, no after");

  const auto failing = bk::power_record({kP2}, 3, 9751, 2100, "nvmlDeviceGetClockInfo (memory): Unknown Error");
  expect(!failing.comparable && failing.reason.rfind("nvmlDeviceGetClockInfo", 0) == 0, "a failed sample: its reason");

  const auto unread = bk::power_record({}, 3, std::nullopt, std::nullopt, "NVML cannot be loaded");
  expect(!unread.comparable && !unread.before && !unread.after && !unread.mem_clock_mhz_min && unread.samples == 0,
         "no state read: everything null, not comparable");

  expect(bk::kMinMemClockRatio == 0.97, "kMinMemClockRatio is 0.97 (tests/conftest.py's MIN_MEM_CLOCK_RATIO too)");
  if (failed == 0) std::printf("bk_power_record: every case holds\n");
  return failed == 0 ? 0 : 1;
}
