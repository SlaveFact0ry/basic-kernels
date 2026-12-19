// The check of the record of the card's state (bk/power_state.h, power_record and comparable), run by ctest as
// bk_power_record: samples of the reference state (P2, 9501 of 9751 MHz), one sample at a lower state in the middle
// of a run (before and after at P2: the run is not comparable), the threshold itself, cards with other maxima, samples
// that do not count (too soon after the reader opened: the run is not comparable), the core clocks, a run whose
// samples stopped, and a state that could not be read; the decisions of measurement mode's lead-in (lead_in_step:
// unavailable, reached, timed out, go on); and measurement mode's processes on the card (in_baseline, processes_reason
// and power_record with the lists): the baseline alone, another process before or after, a display-family process
// there as compute, a name that is only like a baseline name, a list that could not be read, and a run without the
// lists. Exit 0 when every case holds; exit 1 naming each that does not. Opens no device.
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "bk/power_state.h"

namespace {

using bk::GpuProcess;
using bk::PowerSample;
using bk::ProcessList;
using bk::ProcessLists;

const PowerSample kP2{2, 9501, 1695}, kP3{3, 5001, 780}, kP0{0, 9751, 1860};

// name, graphics, compute, MiB
const GpuProcess kXorg{"Xorg", true, false, 167}, kShell{"gnome-shell", true, false, 9};
const GpuProcess kRustdesk{"rustdesk", false, true, 260}, kPython{"python3", false, true, 1024};

ProcessList listed(std::vector<GpuProcess> processes) { return {std::move(processes), ""}; }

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

  // A sample within kNvmlRefresh of the reader's opening (counts false) can be NVML's reading from before the run: the
  // state at the timed launches was not observed, and the run is not comparable whatever the other samples say.
  PowerSample idle{8, 405, 210};
  idle.counts = false;
  PowerSample stale_p2 = kP2;
  stale_p2.counts = false;
  const auto cold = bk::power_record({idle, kP2, kP2}, 3, 9751, 2100, "");
  expect(!cold.comparable && cold.counted == 2 && cold.reason.rfind("the state at the timed launches was not", 0) == 0,
         "a timed sample that does not count: not comparable, with the reason");
  expect(cold.before->pstate == 8 && !cold.before->counts && cold.mem_clock_mhz_min == 9501u,
         "a timed sample that does not count: shown as read, outside min and max");
  expect(!bk::power_record({stale_p2, kP2}, 2, 9751, 2100, "").comparable,
         "a reference-state sample that does not count: still not comparable");
  expect(!bk::power_record({idle, idle}, 2, 9751, 2100, "").comparable, "no sample counts: not comparable");
  const auto cores = bk::power_record({kP2, kP0}, 2, 9751, 2100, "");
  expect(cores.core_clock_mhz_min == 1695u && cores.core_clock_mhz_max == 1860u, "the core clocks: min and max");
  // sample_counts: kNvmlRefresh after the opening, not before.
  const auto opened = std::chrono::steady_clock::time_point{};
  expect(!bk::sample_counts(opened, opened + bk::kNvmlRefresh - std::chrono::milliseconds(1)),
         "a sample 1 ms before kNvmlRefresh: does not count");
  expect(bk::sample_counts(opened, opened + bk::kNvmlRefresh), "a sample at kNvmlRefresh: counts");

  const auto stopped = bk::power_record({kP2, kP2}, 3, 9751, 2100, "");
  expect(!stopped.comparable && stopped.reason == "2 of 3 samples read", "two of three samples: not comparable");
  expect(stopped.before && !stopped.after && stopped.samples == 2, "two of three samples: before, no after");

  const auto failing = bk::power_record({kP2}, 3, 9751, 2100, "nvmlDeviceGetClockInfo (memory): Unknown Error");
  expect(!failing.comparable && failing.reason.rfind("nvmlDeviceGetClockInfo", 0) == 0, "a failed sample: its reason");

  const auto unread = bk::power_record({}, 3, std::nullopt, std::nullopt, "NVML cannot be loaded");
  expect(!unread.comparable && !unread.before && !unread.after && !unread.mem_clock_mhz_min && unread.samples == 0,
         "no state read: everything null, not comparable");

  expect(bk::kMinMemClockRatio == 0.97, "kMinMemClockRatio is 0.97 (tests/conftest.py's MIN_MEM_CLOCK_RATIO too)");

  // Measurement mode's processes on the card.
  expect(bk::kBaselineProcesses.size() == 2 && bk::kBaselineProcesses[0] == "Xorg" &&
             bk::kBaselineProcesses[1] == "gnome-shell",
         "kBaselineProcesses is Xorg and gnome-shell (tests/conftest.py's PROCESS_BASELINE too)");
  expect(bk::in_baseline(kXorg) && bk::in_baseline(kShell), "Xorg and gnome-shell, graphics only: in the baseline");
  expect(!bk::in_baseline({"Xorg", true, true, 167}), "Xorg with a compute context: not in the baseline");
  expect(!bk::in_baseline({"Xorg2", true, false, 1}) && !bk::in_baseline({"gnome-shell-x", true, false, 1}) &&
             !bk::in_baseline({"org", true, false, 1}),
         "names only like a baseline name: not in the baseline (matched exactly)");
  expect(!bk::in_baseline({std::nullopt, true, false, 1}), "a process NVML cannot name: not in the baseline");
  const ProcessLists desktop{listed({kXorg, kShell}), listed({kXorg, kShell})};
  expect(bk::processes_reason(desktop).empty(), "the baseline before and after: no reason");
  const auto measured = bk::power_record({kP2, kP2}, 2, 9751, 2100, "", desktop);
  expect(measured.comparable && measured.processes_reason.empty() && measured.processes_before &&
             measured.processes_before->size() == 2 && measured.processes_after,
         "the baseline and P2 samples: comparable, both lists recorded");
  const auto rustdesk = bk::power_record({kP2, kP2}, 2, 9751, 2100, "",
                                         ProcessLists{listed({kXorg, kShell}), listed({kXorg, kShell, kRustdesk})});
  expect(!rustdesk.comparable && rustdesk.reason.empty(), "rustdesk as compute after: not comparable, clocks fine");
  expect(rustdesk.processes_reason ==
             "processes on the card besides the baseline (Xorg and gnome-shell, graphics "
             "only): rustdesk (compute, 260 MiB) after the last timed launch",
         "rustdesk as compute after: the reason names it, its type, memory and when");
  const auto python = bk::processes_reason({listed({kXorg, kPython}), listed({kXorg, kPython})});
  expect(python ==
             "processes on the card besides the baseline (Xorg and gnome-shell, graphics only): python3 "
             "(compute, 1024 MiB) before the first timed launch; python3 (compute, 1024 MiB) after the last "
             "timed launch",
         "another program before and after: named at both");
  const auto not_listed = bk::power_record(
      {kP2, kP2}, 2, 9751, 2100, "",
      ProcessLists{{std::nullopt, "nvmlDeviceGetComputeRunningProcesses_v3: x"}, listed({kXorg, kShell})});
  expect(!not_listed.comparable && !not_listed.processes_before && not_listed.processes_after &&
             not_listed.processes_reason ==
                 "the processes on the card could not be read before the first timed launch: "
                 "nvmlDeviceGetComputeRunningProcesses_v3: x",
         "a list not read: null, the reason says why, not comparable");
  const auto plain = bk::power_record({kP2, kP2}, 2, 9751, 2100, "");
  expect(plain.comparable && !plain.processes_before && !plain.processes_after && plain.processes_reason.empty(),
         "without --measure no list: comparable by the clocks alone");

  // The lead-in's decisions (lead_in_step), a 6 s timeout: no sample; a counted P2 sample; a P3 sample, or a P2 one
  // that does not count yet, before and at the timeout (timed out exactly when the time reaches it).
  using bk::LeadInStep;
  using std::chrono::milliseconds;
  const milliseconds timeout{6000};
  PowerSample early = kP2;
  early.counts = false;
  expect(bk::lead_in_step(std::nullopt, 9751, milliseconds{10}, timeout) == LeadInStep::Unavailable,
         "lead-in: no sample is unavailable");
  expect(bk::lead_in_step(kP2, 9751, milliseconds{1200}, timeout) == LeadInStep::Reached,
         "lead-in: a counted P2 sample reaches the state");
  expect(bk::lead_in_step(kP3, 9751, milliseconds{5999}, timeout) == LeadInStep::GoOn,
         "lead-in: P3 before the timeout goes on");
  expect(bk::lead_in_step(kP3, 9751, milliseconds{6000}, timeout) == LeadInStep::TimedOut,
         "lead-in: P3 at the timeout has timed out");
  expect(bk::lead_in_step(early, 9751, milliseconds{500}, timeout) == LeadInStep::GoOn,
         "lead-in: a P2 sample that does not count yet goes on");
  expect(bk::lead_in_step(early, 9751, milliseconds{7000}, timeout) == LeadInStep::TimedOut,
         "lead-in: a P2 sample that never counted times out");
  expect(bk::lead_in_step(kP2, std::nullopt, milliseconds{7000}, timeout) == LeadInStep::TimedOut,
         "lead-in: without the card's maximum the state cannot be reached");
  if (failed == 0) std::printf("bk_power_record: every case holds\n");
  return failed == 0 ? 0 : 1;
}
