"""Tests for scripts/timer_check.py that use no device: its arithmetic, its runner path (the tests' rule), and the
whole script with stand-ins: a stand-in nvidia-smi first on PATH (NVIDIA_SMI: it answers the device check's
queries, and lists a compute process while the file $BK_STANDIN_BUSY exists) and a stand-in bk_cuda that writes a
timing.json of chosen times (and, when asked, makes the device busy after its first run). Both log every call to
$BK_STANDIN_LOG. Also the output directory: only the script's own (its marker file) is written into, of it only the
two case directories are removed, and an --out-dir the script cannot use is refused in one line before the device
check.

The figures of a real run come from
`uv run python scripts/with_device.py cuda -- uv run python scripts/timer_check.py cuda`.
"""

import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "scripts" / "timer_check.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("timer_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look up their module while it runs
    spec.loader.exec_module(module)
    return module


tc = _load_script()

TIMES = {"n1x": [0.0125, 0.0110, 0.0131, 0.0500], "n4x": [0.0480, 0.0420, 0.0476, 0.0440]}  # medians 0.0128, 0.0458
WALL = {"n1x": 0.02013, "n4x": 0.05132}
P2 = {"pstate": 2, "mem_clock_mhz": 9501, "core_clock_mhz": 1695, "counted": True}
P3 = {"pstate": 3, "mem_clock_mhz": 5001, "core_clock_mhz": 780, "counted": True}
P8 = {"pstate": 8, "mem_clock_mhz": 405, "core_clock_mhz": 210, "counted": False}
POWER = {"reason": None, "max_mem_clock_mhz": 9751, "max_core_clock_mhz": 2100, "min_mem_clock_ratio": 0.97,
         "samples": 101, "counted": 101, "before": P2, "after": P2, "mem_clock_mhz_min": 9501,
         "mem_clock_mhz_max": 9501, "core_clock_mhz_min": 1695, "core_clock_mhz_max": 1695, "lead_in": "reached",
         "lead_in_ms": 1203.5, "busy_stretches": 412, "extra_warmup_launches": 0,
         "processes_before": [{"name": "Xorg", "type": "graphics", "used_memory_mib": 167},
                              {"name": "gnome-shell", "type": "graphics", "used_memory_mib": 9}],
         "processes_after": [{"name": "Xorg", "type": "graphics", "used_memory_mib": 167},
                             {"name": "gnome-shell", "type": "graphics", "used_memory_mib": 9}],
         "processes_reason": None}
DESKTOP_TEXT = "Xorg (graphics, 167 MiB), gnome-shell (graphics, 9 MiB)"
ON_THE_CARD = f"on the card: before {DESKTOP_TEXT}; after {DESKTOP_TEXT}"
P3_RUN = {**POWER, "before": P3, "after": P2, "mem_clock_mhz_min": 5001, "core_clock_mhz_min": 780,
          "lead_in": "timed out", "lead_in_ms": 6001.25}
P2_LINE = ("comparable true; before P2 9501/1695 MHz, after P2 9501/1695 MHz; over the 101 of 101 samples that count, "
           "memory clock 9501 to 9501 MHz, SM clock 1695 to 1695 MHz; card maximum 9751/2100 MHz, comparable from "
           "0.97 of the card's maximum memory clock; lead-in reached in 1.2 s, 412 stretches of busy work, 0 warm-up "
           f"launches added; {ON_THE_CARD}")


def timing(case, times=None, **changes):
    times = TIMES[case] if times is None else times
    return {"backend": "cuda", "op": "op00_saxpy", "variant": "naive", "case": case, "timer": "cudaEvent",
            "warmup": 10, "iters_ms": times, "median_ms": statistics.median(times), "host_wall_ms": WALL[case],
            "measure": True, "power_state": POWER, "comparable": True, **changes}


def test_figures_are_the_ratio_the_wall_difference_and_the_spread():
    found = tc.figures({case: timing(case) for case in ("n1x", "n4x")})
    assert found.ratio == pytest.approx(0.0458 / 0.0128)
    assert found.wall_minus_device == pytest.approx({"n1x": 0.02013 - 0.0128, "n4x": 0.05132 - 0.0458})
    assert found.spread["n1x"] == pytest.approx((0.0110, 0.0128, 0.0500))
    assert found.spread["n4x"] == pytest.approx((0.0420, 0.0458, 0.0480))


@pytest.mark.parametrize("change", [{"timer": "none", "iters_ms": [], "median_ms": None, "host_wall_ms": None},
                                    {"iters_ms": []}, {"host_wall_ms": None}, {"median_ms": float("nan")},
                                    {"iters_ms": [0.1, True]}],
                         ids=["timer-none", "no-times", "no-wall", "nan", "bool"])
def test_figures_refuse_a_timing_without_device_times(change):
    with pytest.raises(tc.CheckError, match="n4x: timing.json holds no device times"):
        tc.figures({"n1x": timing("n1x"), "n4x": timing("n4x", **change)})


def test_figures_refuse_a_median_of_0_for_n():
    with pytest.raises(tc.CheckError, match="n1x: median_ms is 0.0, not a positive time"):
        tc.figures({"n1x": timing("n1x", [0.0, 0.0]), "n4x": timing("n4x")})


def test_the_steps_are_the_finest_difference_and_the_most_frequent_values():
    times = [0.013312, 0.014336, 0.014336, 0.013312, 0.014336, 0.014368]
    assert tc._finest_step(times) == pytest.approx(0.000032)
    assert tc._frequent(times) == [(0.014336, 3), (0.013312, 2)]
    assert tc._frequent([0.2, 0.1]) == [(0.1, 1), (0.2, 1)]  # equal counts: the smaller value first
    assert tc._finest_step([0.5, 0.5]) is None


def test_the_report_prints_each_figure_to_its_digits():
    found = tc.figures({case: timing(case) for case in ("n1x", "n4x")})
    lines = tc.report("cuda", "cudaEvent", {"n1x": Path("a/timing.json"), "n4x": Path("b/timing.json")}, found)
    assert lines == ["timer check, cuda: op00_saxpy naive, --warmup 10 --iters 100 --measure, timer cudaEvent",
                     "  read n1x: a/timing.json", "  read n4x: b/timing.json",
                     "measurement mode as recorded: n1x true; n4x true",
                     f"card state, n1x: {P2_LINE}", f"card state, n4x: {P2_LINE}",
                     "pair n1x | n4x, the size ratio's: memory clock 9501 | 9501 MHz, SM clock 1695 | 1695 MHz, "
                     "SM spread 0.0% | 0.0%",
                     "size ratio, median_ms(n4x) / median_ms(n1x): 3.5781",
                     "device-to-wall difference, host_wall_ms - median_ms: n1x 0.0073 ms; n4x 0.0055 ms",
                     "iteration spread, iters_ms min / median / max: n1x 0.0110 / 0.0128 / 0.0500 ms; "
                     "n4x 0.0420 / 0.0458 / 0.0480 ms",
                     "timer steps, finest difference between two iters_ms values; the two most frequent values: "
                     "n1x 0.600 us; 11.000 us x1, 12.500 us x1 | n4x 0.400 us; 42.000 us x1, 44.000 us x1"]


# n4x's state as recorded: (power_state, comparable), and the line that shows it
STATES = {
    "lower-state": ((P3_RUN, False),
                    "card state, n4x: comparable false; before P3 5001/780 MHz, after P2 9501/1695 MHz; over the 101 "
                    "of 101 samples that count, memory clock 5001 to 9501 MHz, SM clock 780 to 1695 MHz; card maximum "
                    "9751/2100 MHz, comparable from 0.97 of the card's maximum memory clock; lead-in timed out in "
                    f"6.0 s, 412 stretches of busy work, 0 warm-up launches added; {ON_THE_CARD}"),
    "not-observed": (({**POWER, "reason": "the state at the timed launches was not observed: 1 of 101 samples ...",
                       "counted": 100, "before": P8, "lead_in": "unavailable (none)", "lead_in_ms": 0.0,
                       "busy_stretches": 0}, False),
                     "card state, n4x: comparable false; before P8 405/210 MHz (not counted), after P2 9501/1695 "
                     "MHz; over the 100 of 101 samples that count, memory clock 9501 to 9501 MHz, SM clock 1695 to "
                     "1695 MHz; card maximum 9751/2100 MHz, comparable from 0.97 of the card's maximum memory clock; "
                     "lead-in unavailable (none) in 0.0 s, 0 stretches of busy work, 0 warm-up launches added; "
                     f"{ON_THE_CARD}; the state at the timed launches was not observed: 1 of 101 samples ..."),
    # measurement mode's process rule: rustdesk on the card as compute after the last timed launch (bk/power_state.h)
    "another-process": (({**POWER, "processes_after": [*POWER["processes_after"],
                                                       {"name": "rustdesk", "type": "compute", "used_memory_mib": 260}],
                          "processes_reason": "processes on the card besides the baseline (Xorg and gnome-shell, "
                                              "graphics only): rustdesk (compute, 260 MiB) after the last timed "
                                              "launch"}, False),
                        P2_LINE.replace("comparable true", "card state, n4x: comparable false").replace(
                            f"after {DESKTOP_TEXT}", f"after {DESKTOP_TEXT}, rustdesk (compute, 260 MiB)")
                        + "; processes on the card besides the baseline (Xorg and gnome-shell, graphics only): "
                          "rustdesk (compute, 260 MiB) after the last timed launch"),
    # a run without --measure records no list (and is mostly not comparable)
    "no-list": (({**POWER, "processes_before": None, "processes_after": None}, False),
                "card state, n4x: " + P2_LINE.replace("comparable true", "comparable false").replace(
                    ON_THE_CARD, "no processes recorded (only in measurement mode)")),
    "flag-as-written": ((POWER, "yes"), f"card state, n4x: {P2_LINE.replace('comparable true', 'comparable \"yes\"')}"),
    "nothing-recorded": (None, 'card state, n4x: no "comparable" recorded (the run wrote no power_state)'),
}


@pytest.mark.parametrize("key", STATES)
def test_a_run_that_is_not_comparable_is_shown_and_its_figures_marked(key):
    """The state line shows "comparable" exactly as written (or that there is none); every figure of that run, and the
    size ratio, which it enters, carry the mark; n1x's do not. The figures themselves are unchanged."""
    state, line = STATES[key]
    n4x = timing("n4x", power_state=state[0], comparable=state[1]) if state else {
        name: value for name, value in timing("n4x").items() if name not in ("power_state", "comparable", "measure")}
    found = tc.figures({"n1x": timing("n1x"), "n4x": n4x})
    lines = tc.report("cuda", "cudaEvent", {"n1x": Path("a/timing.json"), "n4x": Path("b/timing.json")}, found)
    assert lines[4:6] == [f"card state, n1x: {P2_LINE}", line]
    assert lines[7].startswith("size ratio, median_ms(n4x) / median_ms(n1x): 3.5781 [from runs that are not "
                               "comparable: n4x]")
    assert lines[8] == ("device-to-wall difference, host_wall_ms - median_ms: n1x 0.0073 ms; n4x 0.0055 ms "
                        "[not comparable]")
    assert lines[9].endswith("n4x 0.0420 / 0.0458 / 0.0480 ms [not comparable]") and "0.0500 ms;" in lines[9]
    assert lines[10].endswith("44.000 us x1 [not comparable]") and "12.500 us x1 |" in lines[10]


@pytest.mark.parametrize("a, b, difference", [
    ((1000, 1000), (950, 950), 0.05),      # exactly 5 %, against the larger: not marked
    ((1000, 1000), (949, 949), 0.051),     # just over 5 %: marked
    ((1215, 1440), (1215, 1440), 0.15625),  # the same range: its own spread counts
    ((1695, 1695), (1215, 1440), 0.2832),  # the extremes, not the midpoints
    ((780, 1695), (1695, 1695), 0.5398),
], ids=["5.0-percent", "5.1-percent", "same-range", "apart", "range-reaching-it"])
def test_core_difference_is_the_largest_relative_difference_of_the_ranges(a, b, difference):
    assert tc.core_difference(a, b) == pytest.approx(difference, abs=1e-4)
    assert tc.core_difference(b, a) == tc.core_difference(a, b)


def test_a_pair_whose_core_clocks_differ_by_more_than_5_percent_is_marked():
    """CORE_CLOCK_TOLERANCE is the owner's 5 %: 1000 vs 950 MHz passes, 1000 vs 949 MHz is marked, with both ranges
    and the difference; a run without a counted sample leaves the pair not compared."""
    def power(low, high):
        return {**POWER, "core_clock_mhz_min": low, "core_clock_mhz_max": high}
    assert tc.CORE_CLOCK_TOLERANCE == 0.05
    assert tc.pair_mark("a", power(1000, 1000), "b", power(950, 950)) == ""
    assert tc.pair_mark("a", power(1000, 1000), "b", power(949, 949)) == " [core clocks differ: 1000 vs 949 MHz, 5.1%]"
    assert tc.pair_mark("a", power(1215, 1440), "b", power(1695, 1695)) == (
        " [core clocks differ: 1215-1440 vs 1695 MHz, 28.3%]")
    unseen = {**POWER, "counted": 0, "core_clock_mhz_min": None, "core_clock_mhz_max": None}
    assert tc.pair_mark("n1x", unseen, "n4x", POWER) == " [core clocks not compared: n1x has no counted sample]"
    assert tc.pair_mark("n1x", None, "n4x", unseen) == (
        " [core clocks not compared: n1x recorded no clock; n4x has no counted sample]")
    assert tc.pair_mark("n1x", None, "n4x", None) == " [core clocks not compared: n1x and n4x recorded no clock]"
    assert tc.pair_line("pair n1x | n4x", "n1x", None, "n4x", None) == (
        "pair n1x | n4x: no clocks recorded (the runs wrote no power_state) [core clocks not compared: n1x and n4x "
        "recorded no clock]")


@pytest.mark.parametrize("a, b, mark", [
    ((1000, 1099), (1100, 1200), " [core clocks differ: 1000-1099 vs 1100-1200 MHz, 16.7%]"),  # 1 MHz apart
    ((1000, 1100), (1100, 1200), " [core clocks vary: 1000-1100 vs 1100-1200 MHz, up to 16.7% apart]"),  # touching
    ((1215, 1440), (1215, 1440), " [core clocks vary: 1215-1440 vs 1215-1440 MHz, up to 15.6% apart]"),  # identical
    ((780, 1695), (1260, 1260), " [core clocks vary: 780-1695 vs 1260 MHz, up to 38.1% apart]"),  # one inside
    ((1230, 1305), (1275, 1275), ""),  # inside, 3.5 % at most: no mark
], ids=["apart-by-1", "touching", "identical", "inside", "inside-within-5-percent"])
def test_the_mark_says_differ_only_when_the_ranges_share_no_value(a, b, mark):
    """The trigger is core_difference over 5 % either way; ranges that share a value, touching ones included, read
    "vary", and only ranges that share none "differ"."""
    def power(clocks):
        return {**POWER, "core_clock_mhz_min": clocks[0], "core_clock_mhz_max": clocks[1]}
    assert tc.pair_mark("a", power(a), "b", power(b)) == mark
    assert tc.overlap(a, b) == tc.overlap(b, a) == ("differ" not in mark)


def test_the_spread_is_a_runs_own_range_against_its_highest():
    assert [tc.spread(clocks) for clocks in ((1230, 1305), (1260, 1260), (780, 1695), None)] == [
        "5.7%", "0.0%", "54.0%", "-"]


def test_the_size_ratio_carries_the_pair_mark():
    """n1x and n4x with core clocks 25.7 % apart: the pair line shows both runs' clocks, and the size ratio, the figure
    derived from the pair, is marked; the per-run figures are not (both runs are comparable)."""
    n4x = timing("n4x", power_state={**POWER, "core_clock_mhz_min": 1260, "core_clock_mhz_max": 1260})
    found = tc.figures({"n1x": timing("n1x"), "n4x": n4x})
    lines = tc.report("cuda", "cudaEvent", {"n1x": Path("a/timing.json"), "n4x": Path("b/timing.json")}, found)
    assert lines[6] == ("pair n1x | n4x, the size ratio's: memory clock 9501 | 9501 MHz, SM clock 1695 | 1260 MHz, "
                        "SM spread 0.0% | 0.0% [core clocks differ: 1695 vs 1260 MHz, 25.7%]")
    assert lines[7] == ("size ratio, median_ms(n4x) / median_ms(n1x): 3.5781 [core clocks differ: 1695 vs 1260 MHz, "
                        "25.7%]")
    assert "[core clocks" not in " ".join(lines[8:]) and "[not comparable]" not in " ".join(lines)


@pytest.mark.parametrize("backend", ["cuda", "vk", "tt"])
def test_the_runner_path_is_the_tests_rule(conftest_module, tmp_path, backend):
    """--build-dir, else $BK_BUILD_DIR, else the preset's directory: tests/conftest.py's runner_path, given the build
    directory its options resolve (relative to the current directory)."""
    def tests_rule(build_dir):
        return conftest_module.runner_path(backend, SimpleNamespace(build_dir=build_dir, fake_runner=None))

    relative = os.path.relpath(tmp_path / "given")
    assert tc.runner_path(backend, relative, environ={}) == tests_rule((tmp_path / "given").resolve())
    assert tc.runner_path(backend, None, environ={"BK_BUILD_DIR": relative}) == tests_rule(tmp_path / "given")
    assert tc.runner_path(backend, str(tmp_path / "a"), environ={"BK_BUILD_DIR": "b"}) == tests_rule(tmp_path / "a")
    assert tc.runner_path(backend, None, environ={"BK_BUILD_DIR": ""}) == tests_rule(None)
    assert tc.runner_path(backend, None, environ={}) == tests_rule(None)


NVIDIA_SMI = '''\
#!/bin/sh
echo "nvidia-smi $*" >> "$BK_STANDIN_LOG"
case "$1" in
    --query-gpu=*) echo "NVIDIA GeForce RTX 3090" ;;
    --query-compute-apps=*) if [ -e "$BK_STANDIN_BUSY" ]; then echo "4242, /usr/bin/python3, 1024"; fi ;;
esac
exit 0
'''

# A stand-in bk_cuda: logs its arguments, and for `run` writes timing.json with the times of TIMES and WALL; with
# BK_STANDIN_BUSY_AFTER_RUN set, it makes the device busy when it ends (another process takes it).
BK_RUNNER = '''\
import json, os, statistics, sys
from pathlib import Path

with open(os.environ["BK_STANDIN_LOG"], "a") as log:
    log.write("bk_{backend} " + " ".join(sys.argv[1:]) + "\\n")
arguments = [argument for argument in sys.argv[3:] if argument != "--measure"]
options = dict(zip(arguments[0::2], arguments[1::2]))
if os.environ.get("BK_STANDIN_FAIL") == "{backend}" or (
        os.environ.get("BK_STANDIN_FAIL_OUT") and os.environ["BK_STANDIN_FAIL_OUT"] in options["--out"]):
    sys.exit("bk_{backend}: error: the stand-in fails")
case = Path(options["--case"]).name
times, wall = {times}[case], {wall}[case]
if "_after_" in Path(options["--out"]).name:  # a pair's second run: its times scaled, to make an order effect
    times = [time * float(os.environ.get("BK_STANDIN_AFTER_SCALE") or 1) for time in times]
timing = {{"backend": "{backend}", "op": sys.argv[2], "variant": options["--variant"], "case": case,
          "timer": "{timer}", "warmup": int(options["--warmup"]), "iters_ms": times,
          "median_ms": statistics.median(times), "host_wall_ms": wall, "measure": "--measure" in sys.argv,
          **{states}[case]}}
(Path(options["--out"]) / "timing.json").write_text(json.dumps(timing))
if os.environ.get("BK_STANDIN_BUSY_AFTER_RUN"):
    Path(os.environ["BK_STANDIN_BUSY"]).touch()
'''


# The stand-in runners' states: bk_cuda's n1x comparable, n4x not; bk_vk's both comparable, at a lower core clock.
STAND_IN = {"n1x": {"power_state": POWER, "comparable": True},
            "n4x": {"power_state": P3_RUN, "comparable": False}}
VK_POWER = {**POWER, "core_clock_mhz_min": 1260, "core_clock_mhz_max": 1260}
VK_STAND_IN = {case: {"power_state": VK_POWER, "comparable": True} for case in ("n1x", "n4x")}
VK_TIMES = {case: [time * 2 for time in times] for case, times in TIMES.items()}


@pytest.fixture
def stand_ins(tmp_path):
    """script(gpu, out, backends, build_dirs, fail, fail_out, after_scale) -> (completed process, log lines):
    timer_check.py BACKENDS
    (default cuda) with the stand-in nvidia-smi first on PATH (gpu: "free", "busy", or "busy-after-a-run"), a
    --build-dir for each of build_dirs (default: tmp_path/build, which holds the stand-in bk_cuda and bk_vk),
    --cases-dir with op00_saxpy's two case directories (empty: the stand-ins read nothing) and --out-dir out
    (tmp_path/out). fail names a backend whose stand-in exits 1 without writing anything, fail_out a text of --out for
    which every stand-in does; after_scale multiplies the times of a pair's second run (an --out named *_after_*)."""
    nvidia_smi = tmp_path / "path" / "nvidia-smi"
    runners = {"cuda": BK_RUNNER.format(backend="cuda", timer="cudaEvent", times=TIMES, wall=WALL, states=STAND_IN),
               "vk": BK_RUNNER.format(backend="vk", timer="vk_timestamp", times=VK_TIMES, wall=WALL,
                                      states=VK_STAND_IN)}
    for path, text in ((nvidia_smi, NVIDIA_SMI),
                       *((tmp_path / "build" / "bin" / f"bk_{backend}", f"#!{sys.executable}\n" + text)
                         for backend, text in runners.items())):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    for case in ("n1x", "n4x"):
        (tmp_path / "cases" / "op00_saxpy" / case).mkdir(parents=True)
    log, busy = tmp_path / "calls.log", tmp_path / "busy"

    def script(gpu, out=None, backends=("cuda",), build_dirs=(tmp_path / "build",), fail="", fail_out="",
               after_scale=""):
        log.unlink(missing_ok=True)
        busy.unlink(missing_ok=True)
        if gpu == "busy":
            busy.touch()
        done = subprocess.run([sys.executable, str(SCRIPT), *backends, *(f"--build-dir={path}" for path in build_dirs),
                               f"--cases-dir={tmp_path / 'cases'}", f"--out-dir={out or tmp_path / 'out'}"],
                              capture_output=True, text=True, timeout=120,
                              env={**os.environ, "PATH": f"{nvidia_smi.parent}{os.pathsep}{os.environ['PATH']}",
                                   "BK_STANDIN_LOG": str(log), "BK_STANDIN_BUSY": str(busy),
                                   "BK_STANDIN_BUSY_AFTER_RUN": "1" if gpu == "busy-after-a-run" else "",
                                   "BK_STANDIN_FAIL": fail, "BK_STANDIN_FAIL_OUT": fail_out,
                                   "BK_STANDIN_AFTER_SCALE": after_scale})
        return done, log.read_text().splitlines() if log.exists() else []

    return script


def test_a_busy_device_stops_the_check_before_any_runner_starts(stand_ins, tmp_path):
    done, calls = stand_ins("busy")
    assert done.returncode == 1, done.stdout + done.stderr
    assert calls and all(call.startswith("nvidia-smi ") for call in calls)  # the device check ran, no runner did
    assert "the device is not available, so the run of n1x was not started" in done.stderr
    assert "busy: on NVIDIA GeForce RTX 3090, outside the display family" in done.stderr and done.stdout == ""
    assert not (tmp_path / "out").exists()


def test_with_the_device_free_the_check_prints_the_figures_of_the_two_files_it_read(stand_ins, tmp_path):
    done, calls = stand_ins("free")
    assert done.returncode == 0, done.stdout + done.stderr
    runs = [call for call in calls if call.startswith("bk_cuda ")]
    assert [call.split()[2] for call in runs] == ["op00_saxpy"] * 2 and all("--variant naive" in call for call in runs)
    assert all(call.endswith(" --measure") for call in runs), runs  # measurement mode: the script collects times
    # The device check (its three queries) before each run.
    first, second = calls.index(runs[0]), calls.index(runs[1])
    assert first == 3 and second == first + 4 and all(call.startswith("nvidia-smi ") for call in
                                                      calls[:first] + calls[first + 1:second]), calls
    files = {case: tmp_path / "out" / "cuda" / case / "timing.json" for case in ("n1x", "n4x")}
    assert all(f"  read {case}: {path}" in done.stdout.splitlines() for case, path in files.items())
    found = tc.figures({case: json.loads(path.read_text()) for case, path in files.items()})
    assert done.stdout.splitlines()[3:] == tc.report("cuda", "cudaEvent", files, found)[3:]
    # Shown as the files hold it; not comparable is not a failure (exit 0 above).
    assert done.stdout.splitlines()[3:6] == ["measurement mode as recorded: n1x true; n4x true",
                                             f"card state, n1x: {P2_LINE}", STATES["lower-state"][1]]
    assert "[from runs that are not comparable: n4x]" in done.stdout


SECOND_RUN_SENTENCE = ("in each pair the second run starts on a card the first has just used; the two orders show "
                      "what that does (no record holds the state a run began in: a card-state line's \"before\" is "
                      "the sample after the warm-up and the lead-in)")
CUDA_VK_ORDER = ("run order (one after the other, each after its device check): 1 cuda n1x (cuda's figures), 2 cuda "
                 "n4x (cuda's figures; n4x pair, cuda first), 3 vk n4x (n4x pair, cuda first), 4 vk n1x (vk's "
                 "figures), 5 vk n4x (vk's figures; n4x pair, vk first), 6 cuda n4x (n4x pair, vk first)")
N4X_MARKS = "[from runs that are not comparable: cuda] [core clocks vary: 780-1695 vs 1260 MHz, up to 38.1% apart]"
N4X_CLOCKS = ("memory clock 5001-9501 | 9501 MHz, SM clock 780-1695 | 1260 MHz, SM spread 54.0% | 0.0% [core clocks "
              "vary: 780-1695 vs 1260 MHz, up to 38.1% apart]")


def runs_made(calls):
    """(runner, --case's last component, --out from its backend's directory) of each runner call, in order."""
    made = []
    for call in calls:
        if call.startswith("bk_"):
            words = call.split()
            out = Path(words[words.index("--out") + 1])
            made.append((words[0], Path(words[words.index("--case") + 1]).name, f"{out.parent.name}/{out.name}"))
    return made


def test_two_backends_are_compared_on_the_large_case_in_both_orders(stand_ins, tmp_path):
    """cuda vk: six runs, one at a time each after its device check (never two runners at once), in the order
    cuda n1x, cuda n4x, vk n4x, vk n1x, vk n4x, cuda n4x, each into its own directory; the run order with each run's
    use; each backend's figures from its n1x and n4x; n1x not compared; n4x's pair in both orders, each with the
    ratio vk/cuda, both runs' comparable as written, the clocks and the card state of the pair's second run; and the
    order line, unmarked (both ratios 2.0000). vk's core clock (1260 MHz) is within cuda n4x's 780-1695: "vary". No
    mean anywhere. A mark is no failure: exit 0."""
    done, calls = stand_ins("free", backends=("cuda", "vk"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert runs_made(calls) == [("bk_cuda", "n1x", "cuda/n1x"), ("bk_cuda", "n4x", "cuda/n4x"),
                                ("bk_vk", "n4x", "vk/n4x_after_cuda"), ("bk_vk", "n1x", "vk/n1x"),
                                ("bk_vk", "n4x", "vk/n4x"), ("bk_cuda", "n4x", "cuda/n4x_after_vk")]
    checks = [index for index, call in enumerate(calls) if call.startswith("nvidia-smi --query-gpu")]
    runners = [index for index, call in enumerate(calls) if call.startswith("bk_")]
    assert len(checks) == 6 and all(check < run for check, run in zip(checks, runners))  # a check before each run
    assert all(earlier < check for earlier, check in zip(runners, checks[1:]))  # and after the run before it
    lines = done.stdout.splitlines()
    assert lines[0] == CUDA_VK_ORDER
    assert lines[1].startswith("timer check, cuda:") and any(line.startswith("timer check, vk:") for line in lines)
    cross = lines[lines.index("backends compared, cuda | vk: op00_saxpy naive, only on the large performance case "
                              "n4x, ratio median_ms(vk) / median_ms(cuda) in both orders"):]
    out = tmp_path / "out"
    assert [line for line in cross[1:] if not line.startswith("  card state, ")] == [
        SECOND_RUN_SENTENCE,
        "n1x: backends not compared: not a large performance case",
        f"n4x, cuda first: median_ms 0.0458 | 0.0916, ratio 2.0000 {N4X_MARKS}; comparable false | true",
        f"  n4x clocks, cuda first: {N4X_CLOCKS}",
        f"  read vk n4x_after_cuda: {out / 'vk' / 'n4x_after_cuda' / 'timing.json'}",
        f"n4x, vk first: median_ms 0.0458 | 0.0916, ratio 2.0000 {N4X_MARKS}; comparable false | true",
        f"  n4x clocks, vk first: {N4X_CLOCKS}",
        f"  read cuda n4x_after_vk: {out / 'cuda' / 'n4x_after_vk' / 'timing.json'}",
        "n4x order: ratio 2.0000 (cuda first) | 2.0000 (vk first), 0.0% apart; median_ms first | later: cuda 0.0458 | "
        "0.0458; vk 0.0916 | 0.0916"]
    states = [line for line in cross if line.startswith("  card state, ")]
    assert [line.split(":")[0] for line in states] == ["  card state, vk n4x_after_cuda",
                                                       "  card state, cuda n4x_after_vk"]
    assert "comparable true" in states[0] and "comparable false" in states[1]
    assert "on the card: before Xorg" in states[0]
    assert "mean" not in done.stdout and "average" not in done.stdout


def test_an_order_effect_is_marked_and_both_ratios_keep_one_direction(stand_ins):
    """Each pair's second run 1.2 times slower: cuda first, vk/cuda = 0.10992 / 0.0458 = 2.4000; vk first, vk/cuda =
    0.0916 / 0.05496 = 1.6667, still vk over cuda; 2.4 / 1.6667 - 1 = 44.0 % apart, more than 5 %: marked."""
    done, _ = stand_ins("free", backends=("cuda", "vk"), after_scale="1.2")
    assert done.returncode == 0, done.stdout + done.stderr
    lines = done.stdout.splitlines()
    assert [line.split(", ratio ")[1].split()[0] for line in lines if line.startswith("n4x, ")] == ["2.4000", "1.6667"]
    (order,) = [line for line in lines if line.startswith("n4x order: ")]
    assert order == ("n4x order: ratio 2.4000 (cuda first) | 1.6667 (vk first), 44.0% apart; median_ms first | "
                     "later: cuda 0.0458 | 0.0550; vk 0.0916 | 0.1099 [order differs: the two orders' ratios are "
                     "44.0% apart, more than 5%]")


def test_the_order_is_the_one_given(stand_ins):
    """vk cuda: vk's runs first; the ratio is cuda's over vk's in both orders."""
    done, calls = stand_ins("free", backends=("vk", "cuda"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert [made[0] for made in runs_made(calls)] == ["bk_vk", "bk_vk", "bk_cuda", "bk_cuda", "bk_cuda", "bk_vk"]
    lines = done.stdout.splitlines()
    assert lines[0].startswith("run order (one after the other, each after its device check): 1 vk n1x (vk's figures)")
    assert ("backends compared, vk | cuda: op00_saxpy naive, only on the large performance case n4x, ratio "
            "median_ms(cuda) / median_ms(vk) in both orders") in lines
    assert [line for line in lines if line.startswith("n4x, ")][0].startswith(
        "n4x, vk first: median_ms 0.0916 | 0.0458, ratio 0.5000")


@pytest.mark.parametrize("one, other, marked", [
    (1.0, 1.05, False), (1.05, 1.0, False),  # exactly 5 % apart: not marked
    (1.0, 1.0501, True), (1.0501, 1.0, True),
    (0.9816, 1 / 1.0005, False),  # recorded n4x orders, 1.8 % apart
    (1.1429, 1 / 0.7950, True),  # recorded n1x orders, 10.1 % apart
], ids=["5-percent", "5-percent-swapped", "above", "above-swapped", "recorded-n4x", "recorded-n1x"])
def test_the_order_mark_is_the_larger_ratio_over_the_smaller(one, other, marked):
    assert tc.ORDER_TOLERANCE == 0.05 and tc.LARGE_CASE == "n4x"
    assert tc.order_difference(one, other) == pytest.approx(max(one, other) / min(one, other) - 1)
    assert (tc.order_mark(one, other) != "") is marked
    if marked:
        assert tc.order_mark(one, other) == (f" [order differs: the two orders' ratios are "
                                             f"{100 * tc.order_difference(one, other):.1f}% apart, more than 5%]")


def test_a_tt_pair_is_marked_not_comparable_and_without_clocks(tmp_path):
    """cuda and tt (bk_tt records neither "comparable" nor power_state): both pairs say tt is not comparable and that
    tt recorded no clock; the order line is made as for any pair."""
    def run(backend, median):
        timing = {"backend": backend, "median_ms": median}
        if backend == "cuda":
            timing.update(comparable=True, power_state={"core_clock_mhz_min": 1695, "core_clock_mhz_max": 1695,
                                                        "mem_clock_mhz_min": 9501, "mem_clock_mhz_max": 9501})
        return timing, tmp_path / backend / "timing.json"
    runs = {("cuda", "n4x"): run("cuda", 0.0635), ("tt", "n4x_after_cuda"): run("tt", 0.5),
            ("tt", "n4x"): run("tt", 0.5), ("cuda", "n4x_after_tt"): run("cuda", 0.0635)}
    lines = tc.cross_report(("cuda", "tt"), runs)
    pairs = [line for line in lines if line.startswith("n4x, ")]
    assert len(pairs) == 2 and all("[from runs that are not comparable: tt] [core clocks not compared: tt recorded "
                                   "no clock]" in line for line in pairs), pairs
    assert any(line.startswith("n4x order: ratio 7.8740 (cuda first) | 7.8740 (tt first), 0.0% apart")
               for line in lines)


def test_when_a_later_run_fails_what_was_measured_is_printed(stand_ins):
    """cuda vk with run 6 (cuda n4x after vk) failing: both backends' figures, the cuda-first pair, the vk-first pair
    and the order line not compared; the failed run on stderr; exit 1. With bk_vk failing (run 3): cuda's figures
    and neither pair. With bk_cuda failing (run 1): nothing printed, vk never runs."""
    done, calls = stand_ins("free", backends=("cuda", "vk"), fail_out="n4x_after_vk")
    assert done.returncode == 1, done.stdout + done.stderr
    lines = done.stdout.splitlines()
    assert lines[0] == CUDA_VK_ORDER and any(line.startswith("timer check, vk:") for line in lines)
    assert any(line.startswith("n4x, cuda first: median_ms 0.0458 | 0.0916") for line in lines)
    assert "n4x, vk first: not compared: a run of the pair was not had" in lines
    assert "n4x order: not compared: a pair was not measured" in lines
    assert "bk_cuda: error: the stand-in fails" in done.stderr and len(runs_made(calls)) == 6
    alone, _ = stand_ins("free")
    done, calls = stand_ins("free", backends=("cuda", "vk"), fail="vk")
    assert done.returncode == 1 and [made[0] for made in runs_made(calls)] == ["bk_cuda", "bk_cuda", "bk_vk"]
    lines = done.stdout.splitlines()
    report = alone.stdout.splitlines()
    assert lines[0] == CUDA_VK_ORDER and lines[1:1 + len(report)] == report, done.stdout
    assert not any(line.startswith("timer check, vk:") for line in lines)
    assert lines[-3:] == ["n4x, cuda first: not compared: a run of the pair was not had",
                          "n4x, vk first: not compared: a run of the pair was not had",
                          "n4x order: not compared: a pair was not measured"]
    assert done.stderr.splitlines()[-1].startswith("timer_check: the figures above are those measured before")
    done, calls = stand_ins("free", backends=("cuda", "vk"), fail="cuda")
    assert done.returncode == 1 and done.stdout == "" and "figures above" not in done.stderr, done.stderr
    assert [made[0] for made in runs_made(calls)] == ["bk_cuda"]


def test_a_build_directory_per_backend(stand_ins, tmp_path):
    """--build-dir once per backend, in their order: bk_vk from its own directory. Given once, it must hold both
    runners: a missing one is reported before any device check or run (exit 1). Given more times than there are
    backends: a usage error (exit 2) before anything is read."""
    vk_build = tmp_path / "vk-build" / "bin"
    vk_build.mkdir(parents=True)
    (tmp_path / "build" / "bin" / "bk_vk").rename(vk_build / "bk_vk")
    done, calls = stand_ins("free", backends=("cuda", "vk"), build_dirs=(tmp_path / "build", vk_build.parent))
    assert done.returncode == 0, done.stdout + done.stderr
    assert [made[0] for made in runs_made(calls)] == ["bk_cuda", "bk_cuda", "bk_vk", "bk_vk", "bk_vk", "bk_cuda"]
    done, calls = stand_ins("free", backends=("cuda", "vk"))
    assert done.returncode == 1 and calls == [] and done.stdout == "", done.stdout + done.stderr
    assert "bk_vk is missing" in done.stderr and "--build-dir, once per backend" in done.stderr, done.stderr
    for backends, count in ((("cuda", "vk"), 3), (("cuda",), 2)):
        done, calls = stand_ins("free", backends=backends, build_dirs=[tmp_path / "build"] * count)
        assert done.returncode == 2 and calls == [], done.stderr
        assert f"--build-dir is given {count} times" in done.stderr, done.stderr


def test_a_device_that_turns_busy_stops_the_check_before_the_second_run(stand_ins, tmp_path):
    done, calls = stand_ins("busy-after-a-run")
    assert done.returncode == 1 and done.stdout == "", done.stdout + done.stderr
    assert [call.split()[6] for call in calls if call.startswith("bk_cuda ")] == [str(tmp_path / "cases" /
                                                                                     "op00_saxpy" / "n1x")]
    assert "the device is not available, so the run of n4x was not started" in done.stderr
    assert not (tmp_path / "out" / "cuda" / "n4x").exists()


def test_of_its_own_directory_the_check_removes_only_the_case_directories(stand_ins, tmp_path):
    """A second run in the directory of a first one (its marker there): n1x/ and n4x/ are written anew, anything
    else in the directory and beside it stays."""
    done, _ = stand_ins("free")
    assert done.returncode == 0, done.stdout + done.stderr
    own = tmp_path / "out" / "cuda"
    left, kept, beside = own / "n1x" / "left.txt", own / "notes.txt", tmp_path / "out" / "other.txt"
    for path in (left, kept, beside):
        path.write_text("not the check's")
    done, _ = stand_ins("free")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not left.exists() and kept.exists() and beside.exists() and (own / "n4x" / "timing.json").is_file()


@pytest.mark.parametrize("layout", ["files-without-the-marker", "a-file", "a-link", "a-dangling-link"])
def test_a_directory_that_is_not_the_checks_own_is_refused_and_left_as_it_is(stand_ins, tmp_path, layout):
    """--out-dir . or any directory whose <backend> entry the script did not make: exit 1 before the device check,
    nothing deleted, created or run."""
    out = tmp_path / "elsewhere"
    own = out / "cuda"
    out.mkdir()
    if layout == "files-without-the-marker":
        (own / "n1x").mkdir(parents=True)
        (own / "n1x" / "data.txt").write_text("someone's")
    elif layout == "a-file":
        own.write_text("someone's")
    elif layout == "a-link":
        (tmp_path / "target").mkdir()
        own.symlink_to(tmp_path / "target")
    else:
        own.symlink_to(tmp_path / "gone")
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if "calls.log" not in path.name)
    done, calls = stand_ins("free", out=out)
    assert done.returncode == 1 and "give another --out-dir" in done.stderr, done.stdout + done.stderr
    assert calls == []
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")
                  if "calls.log" not in path.name) == before


def _unusable_out_dir(tmp_path, layout):
    """Makes the layout under tmp_path; returns (--out-dir, the refusal the script prints after "timer_check: ")."""
    given, link, gone, locked = tmp_path / "elsewhere", tmp_path / "link", tmp_path / "gone", tmp_path / "locked"
    if layout == "a-file":
        given.write_text("someone's")
        return given, f"--out-dir {given}: {given} is not a directory; give another --out-dir"
    if layout == "a-file-above":
        given.write_text("someone's")
        return given / "sub", f"--out-dir {given / 'sub'}: {given} is not a directory; give another --out-dir"
    if layout in ("a-dangling-link", "a-dangling-link-above"):
        link.symlink_to(gone)
        out = link if layout == "a-dangling-link" else link / "sub"
        return out, f"--out-dir {out}: {link} is a symbolic link to {gone}, which is not there; give another --out-dir"
    if layout == "a-link-loop":
        link.symlink_to(link)
        return link, (f"--out-dir {link}: {link} cannot be looked up (Too many levels of symbolic links); "
                      f"give another --out-dir")
    if layout == "a-name-too-long":
        out = tmp_path / ("x" * 300)
        return out, f"--out-dir {out}: {out} cannot be looked up (File name too long); give another --out-dir"
    if layout == "a-directory-above-not-writable":
        locked.mkdir(mode=0o555)
        out = locked / "out"
        return out, (f"{out / 'cuda'} cannot be made or written: this user cannot write in {locked}; "
                     f"give another --out-dir")
    own = given / "cuda"  # its own directory, empty, not writable
    own.mkdir(parents=True, mode=0o555)
    return given, f"{own} cannot be made or written: this user cannot write in {own}; give another --out-dir"


@pytest.mark.parametrize("layout", ["a-file", "a-file-above", "a-dangling-link", "a-dangling-link-above",
                                    "a-link-loop", "a-name-too-long", "a-directory-above-not-writable",
                                    "its-own-directory-not-writable"])
def test_an_out_dir_that_cannot_be_used_is_refused_in_one_line_before_the_device_check(stand_ins, tmp_path, layout):
    """--out-dir a regular file (once a traceback after the device check), or one whose path holds a file, a symbolic
    link to nothing or a loop, a name too long, or a directory to write in that this user may not write in: exit 1
    with one line, before the device check and any runner, nothing made."""
    if layout.endswith("not-writable") and os.geteuid() == 0:
        pytest.skip("root may write in any directory")
    out, refusal = _unusable_out_dir(tmp_path, layout)
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if "calls.log" not in path.name)
    try:
        done, calls = stand_ins("free", out=out)
    finally:
        for path in (tmp_path / "locked", tmp_path / "elsewhere" / "cuda"):
            if path.is_dir() and not path.is_symlink():
                path.chmod(0o755)
    assert done.returncode == 1 and done.stdout == "", done.stdout + done.stderr
    assert done.stderr.splitlines() == [f"timer_check: {refusal}"]
    assert calls == []
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")
                  if "calls.log" not in path.name) == before


def test_a_symbolic_link_to_a_directory_is_followed(stand_ins, tmp_path):
    (tmp_path / "target").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "target")
    done, _ = stand_ins("free", out=tmp_path / "link")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "target" / "cuda" / "n4x" / "timing.json").is_file()


def test_an_empty_directory_is_taken_as_the_checks_own(stand_ins, tmp_path):
    (tmp_path / "out" / "cuda").mkdir(parents=True)
    done, _ = stand_ins("free")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "out" / "cuda" / tc.MARKER).is_file()


def test_a_missing_runner_is_reported_without_reading_the_device(stand_ins, tmp_path):
    (tmp_path / "build" / "bin" / "bk_cuda").unlink()
    done, calls = stand_ins("free")
    assert done.returncode == 1 and "bk_cuda is missing" in done.stderr, done.stdout + done.stderr
    assert calls == []
