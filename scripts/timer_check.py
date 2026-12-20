"""The timer check (CONTEXT §9, "timer check (S4-S6)"): op00_saxpy naive on its cases n1x (N elements) and n4x
(4N), and three figures from their timing.json, printed with the paths of the two files. There is no pass mark:
the figures are reported, not judged.

- size ratio: median_ms(n4x) / median_ms(n1x), the device time's growth with four times the work;
- device-to-wall difference, per size: host_wall_ms - median_ms, what the host's wall clock adds (launch, wait);
- iteration spread, per size: the min, median and max of iters_ms.

A fourth line shows the timer's steps as the run saw them, per size: the finest difference between two iters_ms
values and the two most frequent values. On the RTX 3090 with CUDA 12.4 a run showed most values on multiples of
1.024 us (n1x: 13.312 us 27 times and 14.336 us 43 times, one such step apart) and the others on a grid of 32 ns.
For n1x's kernel of about 14 us one 1.024 us step is about 7 %, so most of n1x's spread is that quantisation, not
a change in the kernel's time.

Before the figures, one line per run gives the card's state as its timing.json records it (bk_cuda and bk_vk,
common/include/bk/power_state.h): "comparable" exactly as written, the pstate and the memory/SM clocks before the
first timed launch and after the last (as read, "(not counted)" when taken too soon to show the state since the run
began), the lowest and highest memory clock and SM clock over the samples that count, the card's maximum, the
lead-in before the first launch (its outcome and length), the stretches of the runner's busy work and the warm-up
launches it added (what measurement mode did: bk_vk's and bk_cuda's lead-ins respectively), and the reason
when the state at the timed launches was not observed; or that the run recorded none. "comparable" certifies the
memory clock only: the SM clocks are shown beside it because a kernel bound by arithmetic can still differ between
two comparable backends. A figure from a run whose "comparable" is not true is marked "[not comparable]" (the size
ratio names the runs), never dropped: it may have been measured at a lower memory clock than the reference state,
so it is not to be compared with one that was not. This is shown, not judged: the exit status does not depend on
it.

The runs are made in measurement mode (--measure, for bk_cuda and bk_vk: common/include/bk/driver.h), since this
script collects times; a line gives the mode as each timing.json records it. bk_tt has no measurement mode and records
no card state (its timing.json has neither "measure" nor power_state), which those lines say. Its op00_saxpy naive
takes bfloat16 inputs and refuses a value that bfloat16 does not represent: its runs take the derived cases of n1x and
n4x (ref/bf16_case.py, made from `bk_tt describe op00_saxpy --variant naive`, x and y rounded once, as the tests run
it), written under <out-dir>/tt/bf16_cases/.

Pairs. Where two runs are compared (n1x with n4x in the size ratio; with two backends, each case's two runs), a line
puts their memory and SM clocks side by side, each as the lowest-highest over the run's samples that count ("no counted
sample" when none does), with each run's own SM clock spread ((highest - lowest) / highest). The pair is marked on every
figure derived from it when its core clocks are more than CORE_CLOCK_TOLERANCE (5 %, decided by the repository owner)
apart, by core_difference: the largest relative difference between a value of one run's range and one of the other's,
against the larger of the two (the ranges' extremes, so an overlap cannot hide a difference, and a run's own spread
counts). The mark's words say which kind: "[core clocks differ: A vs B MHz, P%]" when the two ranges share no value;
"[core clocks vary: A vs B MHz, up to P% apart]" when they do, identical ranges and ranges that touch (one's highest is
the other's lowest) included, since the runs may then have run at one clock while each moved by more than 5 %; "[core
clocks not compared: X has no counted sample]" when a run's core clock was not observed, "[core clocks not compared: X
recorded no clock]" when a run wrote no power_state (bk_tt), whose pair line then says so. "comparable" certifies the
memory clock only; the core clocks decide this mark only. Marks are shown, not judged.

Given two backends A and B (e.g. `cuda vk`), the script checks both runners, both backends' cases and output
directories before the first run, then makes six runs, one after the other with no wait between them, each after its
device check: A n1x, A n4x, B n4x, B n1x, B n4x, A n4x (schedule). Backends are compared only on the large
performance case, LARGE_CASE (n4x), and its pair is measured in both orders: A n4x then B n4x (runs 2 and 3), and
B n4x then A n4x (runs 5 and 6), each pair's first run following its own backend's n1x. It prints the order of the
runs with what each is for; each backend's figures as above, from its n1x and n4x runs (A: 1 and 2, B: 4 and 5);
and the comparison: n1x not compared (not a large performance case); for n4x, each order's pair (the two medians, the
ratio of B over A in both orders, each run's "comparable" as written, the clocks side by side, the core clock mark
and the card state of the pair's second run); and the order line: the two ratios, how far apart they are (the larger
over the smaller, minus 1), each backend's median when it went first and when later, marked "[order differs: ...]"
when that is more than ORDER_TOLERANCE (5 %, provisional). No mean of the two orders is made anywhere. When a run
fails, what was measured before is printed (a backend's figures once its two runs are had, the pairs that were had),
the pairs that were not are said not to be compared, the reason goes to stderr, and the exit status is 1.

Usage, a device command started through scripts/with_device.py with the backends it runs:
    uv run python scripts/with_device.py BACKEND[,BACKEND] -- \
        uv run python scripts/timer_check.py BACKEND [BACKEND] [--build-dir DIR]... [--cases-dir DIR] [--out-dir DIR]

    BACKEND      cuda, vk or tt; a second, different one compares the two
    --build-dir  the runner is DIR/bin/bk_<backend>; without it $BK_BUILD_DIR/bin/bk_<backend>, else
                 build/<preset>/bin/bk_<backend> (cuda: cuda, vk: vulkan, tt: tt): the tests' rule
                 (tests/conftest.py, runner_path), mirrored in runner_path below. Given once, it holds every
                 backend's runner; with two backends it may be given twice, one per backend in their order (two
                 presets' builds); any other count is a usage error (exit 2)
    --cases-dir  the cases: without it $BK_CASES_DIR, else cases/ (tests/case_files.py, cases_dir)
    --out-dir    default out/timer_check: the runs write <out-dir>/<backend>/n1x/ and n4x/ (with two backends also
                 n4x_after_<the other backend>/, the pair's second run; tt: and bf16_cases/), making the directories
                 that are missing. The script marks <out-dir>/<backend> as its own (MARKER) and removes only those
                 directories in it before it runs again. It refuses (exit 1, nothing deleted or made) a
                 <out-dir>/<backend> that holds files and no MARKER or is not a directory of its own, and an --out-dir
                 it cannot use: a part of its path that is not a directory (a file, a symbolic link to nothing) or
                 cannot be looked up (a symbolic link loop, a name too long), or a directory it would write in that this
                 user may not write in.

Before each run, the device check of scripts/device_check.py BACKEND (CONTEXT §1.7; its function check_backends, the
one scripts/with_device.py runs): the runs are minutes apart, so the script checks again before every run itself,
and it is started through the wrapper like every device command. When the device is not available, that run and the
ones after it are not started and the check's output is printed as the reason. (A missing runner or
case and a refused output directory are reported before the first check, as the tests do: a check that would
start nothing reads no device.) Each run is the runner's default, --warmup 10 --iters 100, with --measure for
bk_cuda and bk_vk.

Exit status: 0 the figures were printed; 1 they were not, or with two backends only the first's were: the device is
busy or cannot be checked, the runner or a case is missing, the output directory is refused, or a run failed (its
command, exit code and last stderr lines are printed).
"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import stat
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))  # ref/, for bk_tt's derived cases
from ref.bf16_case import Bf16CaseError, DerivedCases, parse_description  # noqa: E402
DEVICE_CHECK = REPOSITORY / "scripts" / "device_check.py"
BACKENDS = ("cuda", "vk", "tt")
PRESETS = {"cuda": "cuda", "vk": "vulkan", "tt": "tt"}  # CMakePresets.json; tests/conftest.py, PRESETS
BUILD_DIR_VARIABLE = "BK_BUILD_DIR"
CASES_DIR_VARIABLE = "BK_CASES_DIR"
DEFAULT_OUT = REPOSITORY / "out" / "timer_check"
MARKER = ".timer_check"  # in <out-dir>/<backend>: the directory was made by this script
DERIVED = "bf16_cases"  # in <out-dir>/tt: bk_tt's derived cases

MEASURE_BACKENDS = ("cuda", "vk")  # take --measure: the runs are made in measurement mode (common/include/bk/driver.h)
# Decided by the repository owner: two runs whose core (SM) clocks differ by more than this fraction are not compared as
# equals; every figure derived from such a pair is marked (core_difference). "comparable" certifies the memory clock
# only.
CORE_CLOCK_TOLERANCE = 0.05

OP, VARIANT = "op00_saxpy", "naive"
CASE_N, CASE_4N = "n1x", "n4x"  # N and 4N elements (ref/case_spec.py, SAXPY_N)
# The large performance case, the only one two backends are compared on: n4x, op00_saxpy's 4N = 2**22 elements, the
# largest tensor the dump writes. Basis, driver 580.196.11, the ratio vk/cuda of two-backend runs in both orders: n1x's
# moved with the order (10.1 % apart), n4x's did not (0.4 % and 1.8 %). The performance cases CONTEXT §6 leaves to a
# later addition to ref/case_spec.py are not there yet. This is one name, not a list, and its run also gives each
# backend's 4N figures: comparing on another case changes this name and the runs made (schedule, prepare_backend,
# prepare_own).
LARGE_CASE = CASE_4N
# PROVISIONAL. A pair is measured in both orders (each backend first); when the larger of the two ratios (the second
# backend named over the first, in both orders) is more than the smaller times 1 + ORDER_TOLERANCE, the order line is
# marked. Basis, driver 580.196.11, the ratios vk/cuda of two-backend runs, first order against the second (the latter
# from cuda/vk taken the other way round): n1x 1.1429 and 1/0.7950 = 1.2579 (10.1 % apart), 1.9168 and 1/0.5132 =
# 1.9486 (1.7 %); n4x 1.0035 and 1/1.0003 = 0.9997 (0.4 %), 0.9816 and 1/1.0005 = 0.9995 (1.8 %). Its limit: a pair
# whose state dropped in both orders (the 1.7 %: vk at P3 both times) is not caught here but by "comparable". The same
# figure as CORE_CLOCK_TOLERANCE. Reproduce: the order line of
# uv run python scripts/with_device.py cuda,vk -- uv run python scripts/timer_check.py cuda vk
ORDER_TOLERANCE = 0.05
WARMUP, ITERS = 10, 100  # the runner's defaults (CONTEXT §7)

RUN_TIMEOUT_S = 600  # the tests' --runner-timeout
STDERR_TAIL_LINES = 20
DIGITS = 4  # decimals of the times in ms: 0.1 us, finer than the 1.024 us step of most times seen (module docstring)
STEP_DIGITS = 3  # decimals of the step line, in us: 1 ns, finer than the 32 ns grid seen

EXIT_PRINTED = 0
EXIT_NOT_MEASURED = 1


class CheckError(Exception):
    """Nothing was measured; the message says why."""


def runner_path(backend, build_dir=None, environ=os.environ):
    """bk_<backend> by the tests' rule (tests/conftest.py, runner_path): <build_dir>/bin/ when given, else
    $BK_BUILD_DIR/bin/, else build/<preset>/bin/ in the repository."""
    if build_dir is None and environ.get(BUILD_DIR_VARIABLE):
        build_dir = environ[BUILD_DIR_VARIABLE]
    if build_dir is not None:
        return Path(build_dir).resolve() / "bin" / f"bk_{backend}"
    return REPOSITORY / "build" / PRESETS[backend] / "bin" / f"bk_{backend}"


def cases_dir(given=None, environ=os.environ):
    """The cases: given, else $BK_CASES_DIR, else cases/ in the repository (tests/case_files.py, cases_dir)."""
    return Path(given or environ.get(CASES_DIR_VARIABLE) or REPOSITORY / "cases").resolve()


@dataclass(frozen=True)
class Figures:
    ratio: float  # median_ms(4N) / median_ms(N)
    wall_minus_device: dict  # {case: host_wall_ms - median_ms}
    spread: dict  # {case: (min, median, max) of iters_ms}
    finest_step: dict  # {case: the smallest difference between two distinct iters_ms values, or None}
    frequent: dict  # {case: [(value, count)] of the two most frequent iters_ms values, the larger count first}
    power: dict  # {case: timing.json's "power_state", or None when it has none}
    comparable: dict  # {case: timing.json's "comparable" as written, or ABSENT}
    measure: dict  # {case: timing.json's "measure" as written, or None when it has none}


ABSENT = object()  # a timing.json without "comparable"


def _is_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finest_step(times):
    distinct = sorted(set(times))
    return min((b - a for a, b in zip(distinct, distinct[1:])), default=None)


def _frequent(times):
    return sorted(Counter(times).items(), key=lambda item: (-item[1], item[0]))[:2]


def figures(timings):
    """The figures from {case: timing.json as a dict} for CASE_N and CASE_4N; CheckError if a file holds no device
    times (timer "none"; iters_ms empty; a time that is not a finite number) or median_ms(N) is not positive."""
    for case, timing in timings.items():
        times = timing.get("iters_ms") if isinstance(timing.get("iters_ms"), list) else []
        values = [*times, timing.get("median_ms"), timing.get("host_wall_ms")]
        if timing.get("timer") in (None, "none") or not times or not all(_is_time(value) for value in values):
            raise CheckError(f"{case}: timing.json holds no device times (timer {timing.get('timer')!r})")
    if not timings[CASE_N]["median_ms"] > 0:
        raise CheckError(f"{CASE_N}: median_ms is {timings[CASE_N]['median_ms']!r}, not a positive time")
    return Figures(
        ratio=timings[CASE_4N]["median_ms"] / timings[CASE_N]["median_ms"],
        wall_minus_device={case: timing["host_wall_ms"] - timing["median_ms"] for case, timing in timings.items()},
        spread={case: (min(timing["iters_ms"]), statistics.median(timing["iters_ms"]), max(timing["iters_ms"]))
                for case, timing in timings.items()},
        finest_step={case: _finest_step(timing["iters_ms"]) for case, timing in timings.items()},
        frequent={case: _frequent(timing["iters_ms"]) for case, timing in timings.items()},
        power={case: timing.get("power_state") for case, timing in timings.items()},
        comparable={case: timing.get("comparable", ABSENT) for case, timing in timings.items()},
        measure={case: timing.get("measure") for case, timing in timings.items()})


def _sample(sample):
    """A sample of power_state: "P2 9501/1695 MHz" (pstate, memory/SM clock), "(not counted)" after one that does not
    count, or "unknown"."""
    if not isinstance(sample, dict):
        return "unknown"
    pstate = "P?" if sample.get("pstate") is None else f"P{sample.get('pstate')}"
    stale = "" if sample.get("counted") is True else " (not counted)"
    return f"{pstate} {sample.get('mem_clock_mhz')}/{sample.get('core_clock_mhz')} MHz{stale}"


def _range(power, kind):
    low, high = power.get(f"{kind}_clock_mhz_min"), power.get(f"{kind}_clock_mhz_max")
    return f"{low} to {high} MHz" if low is not None else "none"


def state_line(case, power, comparable):
    """The card's state of one run as its timing.json records it, "comparable" exactly as written: the samples before
    the first timed launch and after the last (memory/SM clock), the memory and the SM clock over the samples that
    count (only the memory clock decides "comparable": bk/power_state.h), the card's maximum, what measurement mode
    did (the lead-in, the stretches of busy work, the warm-up launches added), the processes on the card before the
    first timed launch and after the last (measurement mode: processes_line), and the reasons when there are any."""
    if comparable is ABSENT:
        return f"card state, {case}: no \"comparable\" recorded (the run wrote no power_state)"
    head = f"card state, {case}: comparable {json.dumps(comparable)}"
    if not isinstance(power, dict):
        return f"{head}; power_state {json.dumps(power)}"
    reasons = "".join(f"; {power[key]}" for key in ("reason", "processes_reason") if power.get(key) is not None)
    return (f"{head}; before {_sample(power.get('before'))}, after {_sample(power.get('after'))}; over the "
            f"{power.get('counted')} of {power.get('samples')} samples that count, memory clock "
            f"{_range(power, 'mem')}, "
            f"SM clock {_range(power, 'core')}; card maximum {power.get('max_mem_clock_mhz')}/"
            f"{power.get('max_core_clock_mhz')} MHz, comparable from {power.get('min_mem_clock_ratio')} of the card's "
            f"maximum memory clock; lead-in {power.get('lead_in')} in {_seconds(power.get('lead_in_ms'))}, "
            f"{power.get('busy_stretches')} stretches of busy work, {power.get('extra_warmup_launches')} warm-up "
            f"launches added; {processes_line(power)}{reasons}")


def processes_line(power):
    """The processes on the card a run recorded (measurement mode, bk/power_state.h): "on the card: before <list>;
    after <list>", each process as "<name> (<type>, <MiB> MiB)", "not read" for a list that could not be, or that no
    list was recorded (a run without --measure)."""
    lists = {when: power.get(f"processes_{when}") for when in ("before", "after")}
    if all(processes is None for processes in lists.values()) and power.get("processes_reason") is None:
        return "no processes recorded (only in measurement mode)"

    def text(processes):
        if processes is None:
            return "not read"
        return ", ".join(f"{process.get('name') or '(name not readable)'} ({process.get('type')}, "
                         f"{process.get('used_memory_mib')} MiB)" for process in processes) or "none"

    return f"on the card: before {text(lists['before'])}; after {text(lists['after'])}"


def _seconds(ms):
    """A lead-in in milliseconds as seconds to 0.1, or as written when it is not a number."""
    return f"{ms / 1000:.1f} s" if isinstance(ms, (int, float)) and not isinstance(ms, bool) else json.dumps(ms)


def _not_comparable(found, case):
    return found.comparable[case] is not True


def clock_range(power, kind):
    """(lowest, highest) of the "mem" or "core" clock over the samples that count, or None when none counts (or the
    run recorded no power_state)."""
    if not isinstance(power, dict) or power.get(f"{kind}_clock_mhz_min") is None:
        return None
    return power[f"{kind}_clock_mhz_min"], power[f"{kind}_clock_mhz_max"]


def _range_text(clocks):
    if clocks is None:
        return "no counted sample"
    low, high = clocks
    return f"{low}" if low == high else f"{low}-{high}"


def core_difference(a, b):
    """How far apart two runs' core clocks are: the largest relative difference between a value of range a and a value
    of range b, (lowest, highest) each, against the larger of the two values: max(|a_high - b_low| / max(a_high,
    b_low), |b_high - a_low| / max(b_high, a_low)). It takes the extremes, so a difference cannot hide in the ranges'
    overlap; the spread within one run counts too (two runs that both range over 1215-1440 MHz differ by 15.6 %)."""
    return max(abs(a[1] - b[0]) / max(a[1], b[0]), abs(b[1] - a[0]) / max(b[1], a[0]))


def overlap(a, b):
    """Whether ranges a and b, (lowest, highest) each, share a value: ranges that touch (a's highest is b's lowest)
    do."""
    return a[0] <= b[1] and b[0] <= a[1]


def spread(clocks):
    """A run's own spread, (highest - lowest) / highest, as printed: "0.0%" for one value, "-" without a range."""
    return "-" if clocks is None else f"{100 * (clocks[1] - clocks[0]) / clocks[1]:.1f}%"


def pair_mark(label_a, power_a, label_b, power_b):
    """The mark of a pair of runs compared with each other, "" when it needs none. The trigger is core_difference
    above CORE_CLOCK_TOLERANCE; the words say what kind of difference it is: "[core clocks differ: A vs B MHz, P%]"
    when the two ranges share no value, "[core clocks vary: A vs B MHz, up to P% apart]" when they do (identical or
    touching ranges included: the runs may have run at the same clock, but each moved by more than the tolerance
    allows a pair). "[core clocks not compared: X has no counted sample]" when a run's core clock was not observed,
    "[core clocks not compared: X recorded no clock]" when a run wrote no power_state."""
    a, b = clock_range(power_a, "core"), clock_range(power_b, "core")
    runs = ((label_a, power_a, a), (label_b, power_b, b))
    unrecorded = [label for label, power, _ in runs if power is None]
    unseen = [label for label, power, clocks in runs if power is not None and clocks is None]
    parts = ([f"{' and '.join(unrecorded)} recorded no clock"] if unrecorded else []) + (
        [f"{' and '.join(unseen)} {'has' if len(unseen) == 1 else 'have'} no counted sample"] if unseen else [])
    if parts:
        return f" [core clocks not compared: {'; '.join(parts)}]"
    difference = core_difference(a, b)
    if difference <= CORE_CLOCK_TOLERANCE:
        return ""
    if overlap(a, b):
        return f" [core clocks vary: {_range_text(a)} vs {_range_text(b)} MHz, up to {100 * difference:.1f}% apart]"
    return f" [core clocks differ: {_range_text(a)} vs {_range_text(b)} MHz, {100 * difference:.1f}%]"


def pair_line(title, label_a, power_a, label_b, power_b):
    """The two runs' memory and core clocks side by side (over the samples that count), each run's own SM clock
    spread, and the pair's mark; for runs that recorded no clock (no power_state: bk_tt), that."""
    a, b = clock_range(power_a, "core"), clock_range(power_b, "core")
    if power_a is None and power_b is None:
        return (f"{title}: no clocks recorded (the runs wrote no power_state)"
                f"{pair_mark(label_a, power_a, label_b, power_b)}")
    return (f"{title}: memory clock {_range_text(clock_range(power_a, 'mem'))} | "
            f"{_range_text(clock_range(power_b, 'mem'))} MHz, SM clock {_range_text(a)} | {_range_text(b)} MHz, "
            f"SM spread {spread(a)} | {spread(b)}{pair_mark(label_a, power_a, label_b, power_b)}")


def report(backend, timer, paths, found):
    """The lines printed for found (Figures), the timing.json files read at paths ({case: path})."""
    ms = f"{{:.{DIGITS}f}}"

    def us(value):
        return f"{value * 1000:.{STEP_DIGITS}f} us"

    def mark(case):
        return " [not comparable]" if _not_comparable(found, case) else ""

    def per_case(values, form, unit=" ms"):
        return "; ".join(f"{case} {form(value)}{unit}{mark(case)}" for case, value in values.items())

    def steps(case):
        finest = "one value only" if found.finest_step[case] is None else us(found.finest_step[case])
        frequent = ", ".join(f"{us(value)} x{count}" for value, count in found.frequent[case])
        return f"{case} {finest}; {frequent}{mark(case)}"

    not_comparable = [case for case in found.comparable if _not_comparable(found, case)]
    ratio_mark = f" [from runs that are not comparable: {', '.join(not_comparable)}]" if not_comparable else ""
    ratio_mark += pair_mark(CASE_N, found.power[CASE_N], CASE_4N, found.power[CASE_4N])
    measure = " --measure" if backend in MEASURE_BACKENDS else ""
    return [f"timer check, {backend}: {OP} {VARIANT}, --warmup {WARMUP} --iters {ITERS}{measure}, timer {timer}",
            *(f"  read {case}: {path}" for case, path in paths.items()),
            "measurement mode as recorded: "
            + "; ".join(f"{case} " + ("not recorded (the runner has no measurement mode)" if found.measure[case] is None
                                      else json.dumps(found.measure[case])) for case in found.measure),
            *(state_line(case, found.power[case], found.comparable[case]) for case in found.comparable),
            pair_line(f"pair {CASE_N} | {CASE_4N}, the size ratio's", CASE_N, found.power[CASE_N], CASE_4N,
                      found.power[CASE_4N]),
            f"size ratio, median_ms({CASE_4N}) / median_ms({CASE_N}): {found.ratio:.{DIGITS}f}{ratio_mark}",
            "device-to-wall difference, host_wall_ms - median_ms: " + per_case(found.wall_minus_device, ms.format),
            "iteration spread, iters_ms min / median / max: "
            + per_case(found.spread, lambda spread: " / ".join(ms.format(value) for value in spread)),
            "timer steps, finest difference between two iters_ms values; the two most frequent values: "
            + " | ".join(steps(case) for case in found.finest_step)]


def _device_check():
    """scripts/device_check.py as a module: the check scripts/with_device.py and the pytest session run."""
    spec = importlib.util.spec_from_file_location("device_check", DEVICE_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def device_available(backend):
    """The device check of backend, scripts/device_check.py's check_backends (the function scripts/with_device.py
    runs): (available, its lines). A check that fails to run counts as not available."""
    try:
        report = _device_check().check_backends([backend])
    except Exception as error:  # noqa: BLE001 - whatever stops the check, the run must not start
        return False, f"scripts/device_check.py could not run: {type(error).__name__}: {error}"
    return report.available, "\n".join(report.lines)


def refuse_unusable(out_dir):
    """CheckError if out_dir (--out-dir as given) cannot be used: a part of its path is there and is not a directory
    (a file, a symbolic link to nothing) or cannot be looked up (a symbolic link loop, no permission, a name too
    long). Symbolic links to directories are followed; the parts that are not there yet are made later. Nothing is
    changed."""
    path = out_dir.absolute()
    for depth in range(1, len(path.parts) + 1):
        part = Path(*path.parts[:depth])
        try:
            part.lstat()
        except FileNotFoundError:
            return  # this part and those below it are not there: prepare_own makes them
        except OSError as error:
            raise CheckError(f"--out-dir {out_dir}: {part} cannot be looked up ({error.strerror}); "
                             f"give another --out-dir") from error
        try:
            mode = part.stat().st_mode
        except FileNotFoundError as error:  # lstat found it, so it is a symbolic link to nothing
            raise CheckError(f"--out-dir {out_dir}: {part} is a symbolic link to {os.readlink(part)}, which is not "
                             f"there; give another --out-dir") from error
        except OSError as error:
            raise CheckError(f"--out-dir {out_dir}: {part} cannot be looked up ({error.strerror}); "
                             f"give another --out-dir") from error
        if not stat.S_ISDIR(mode):
            raise CheckError(f"--out-dir {out_dir}: {part} is not a directory; give another --out-dir")


def refuse_foreign(own):
    """CheckError if own (<out-dir>/<backend>) is there and is not this script's to write into: not a directory of
    its own, or holding files without MARKER. Nothing is changed."""
    if own.is_symlink() or (own.exists() and not own.is_dir()):
        raise CheckError(f"{own} is not a directory of its own; give another --out-dir")
    if own.is_dir() and not (own / MARKER).is_file() and any(own.iterdir()):
        raise CheckError(f"{own} holds files that this script did not write (no {MARKER} there); nothing was deleted "
                         f"or run; give another --out-dir")


def refuse_unwritable(own):
    """CheckError if this user cannot write where the run writes first: in own (<out-dir>/<backend>) when it is there,
    else in the nearest directory above it, where the missing directories are made. Nothing is changed."""
    writable = next(path for path in (own, *own.parents) if path.exists())
    if not os.access(writable, os.W_OK | os.X_OK):
        raise CheckError(f"{own} cannot be made or written: this user cannot write in {writable}; "
                         f"give another --out-dir")


def prepare_own(own):
    """own (<out-dir>/<backend>) with MARKER and without the directories the script writes there: the case
    directories, the second-of-a-pair runs' (LARGE_CASE_after_<backend>) and bk_tt's derived cases."""
    own.mkdir(parents=True, exist_ok=True)
    (own / MARKER).write_text(f"written by scripts/timer_check.py, which removes {CASE_N}/, {CASE_4N}/, "
                              f"{LARGE_CASE}_after_<backend>/ and {DERIVED}/ here before it runs again\n")
    after = [path.name for path in own.glob(f"{LARGE_CASE}_after_*")]
    for case in (CASE_N, CASE_4N, DERIVED, *after):
        path = own / case
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def derived_case(runner, case_dir, own):
    """bk_tt's case for case_dir: the derived case its variant's description gives (ref/bf16_case.py), under
    own/DERIVED; CheckError when it cannot be had."""
    command = [str(runner), "describe", OP, "--variant", VARIANT]
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    if done.returncode != 0:
        raise CheckError(f"`{' '.join(command)}` exited {done.returncode}: {done.stderr.strip()}")
    try:
        derived = DerivedCases(own / DERIVED).case_for(case_dir, parse_description(done.stdout))
    except (Bf16CaseError, OSError, ValueError) as error:
        raise CheckError(f"the derived case of {case_dir} cannot be made: {error}") from error
    return case_dir if derived is None else derived.path


def run_case(runner, case_dir, out, backend):
    """One run of OP VARIANT on case_dir into out, in measurement mode for MEASURE_BACKENDS; CheckError with its
    command, exit code and stderr tail if it fails. Returns timing.json as a dict."""
    command = [str(runner), "run", OP, "--variant", VARIANT, "--case", str(case_dir), "--out", str(out),
               "--warmup", str(WARMUP), "--iters", str(ITERS), *(["--measure"] if backend in MEASURE_BACKENDS else [])]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=RUN_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CheckError(f"`{' '.join(command)}` did not run to its end: {error}") from error
    if done.returncode != 0:
        tail = "\n".join(f"    {line}" for line in done.stderr.splitlines()[-STDERR_TAIL_LINES:])
        raise CheckError(f"`{' '.join(command)}` exited {done.returncode}\n{tail}")
    try:
        return json.loads((out / "timing.json").read_text())
    except (OSError, ValueError) as error:
        raise CheckError(f"{out / 'timing.json'} cannot be read: {error}") from error


def prepare_backend(backend, build_dir, cases, out_dir):
    """The checks made before any run of backend: (runner, {case: case directory}, its output directory). CheckError
    when one fails. out_dir is --out-dir as given: it is checked before it is resolved, as resolving follows the
    symbolic links that it refuses."""
    runner = runner_path(backend, build_dir)
    if not runner.is_file():
        raise CheckError(f"runner {runner} is missing (cmake --preset {PRESETS[backend]} && "
                         f"cmake --build --preset {PRESETS[backend]}, or --build-dir, once per backend when they are "
                         f"built apart, or ${BUILD_DIR_VARIABLE})")
    case_dirs = {case: cases / OP / case for case in (CASE_N, CASE_4N)}
    missing = [str(path) for path in case_dirs.values() if not path.is_dir()]
    if missing:
        raise CheckError(f"missing cases: {', '.join(missing)} (uv run python -m ref.dump --batch 100 --batch 128 "
                         f"--out cases, or --cases-dir or ${CASES_DIR_VARIABLE})")
    refuse_unusable(out_dir)
    own = out_dir.resolve() / backend
    refuse_foreign(own)
    refuse_unwritable(own)
    return runner, case_dirs, own


def run_one(backend, runner, case_dir, own, name, fresh, shown=None):
    """One run of backend after its device check, into own/name (own made fresh first when fresh): (timing, the path
    of its timing.json). CheckError when it cannot be had."""
    available, output = device_available(backend)
    if not available:
        raise CheckError(f"the device is not available, so the run of {shown or name} was not started (CONTEXT "
                         f"§1.7):\n{output}")
    out = own / name
    try:
        if fresh:
            prepare_own(own)
        out.mkdir()
    except OSError as error:  # changed since the checks above, or a failure they cannot see (a full disk)
        raise CheckError(f"{own} cannot be written: {error}") from error
    if backend == "tt":
        case_dir = derived_case(runner, case_dir, own)
    return run_case(runner, case_dir, out, backend), out / "timing.json"


def run_backend(backend, runner, case_dirs, own):
    """Both runs of backend, each after its device check; (timer, {case: timing.json path}, {case: timing}).
    CheckError when they cannot be had."""
    timings, paths = {}, {}
    for case, case_dir in case_dirs.items():
        timings[case], paths[case] = run_one(backend, runner, case_dir, own, case, fresh=not timings)
    return timings[CASE_N].get("timer"), paths, timings


def check(backend, build_dir, cases, out_dir):
    """Run both cases and return the lines to print; CheckError when the figures cannot be had."""
    timer, paths, timings = run_backend(backend, *prepare_backend(backend, build_dir, cases, out_dir))
    return report(backend, timer, paths, figures(timings))


def schedule(first, second):
    """The six runs of two backends, in order: (backend, case, its directory under <out-dir>/<backend>, what it is for).
    Each backend's three figures come from its n1x and LARGE_CASE runs (1 and 2, 4 and 5); the LARGE_CASE pair is
    measured in both orders, each pair's two runs one right after the other (2 then 3, 5 then 6), and each pair's
    first run follows its own backend's n1x, so the two orders differ only in which backend goes first."""
    large = LARGE_CASE
    return [(first, CASE_N, CASE_N, f"{first}'s figures"),
            (first, large, large, f"{first}'s figures; {large} pair, {first} first"),
            (second, large, f"{large}_after_{first}", f"{large} pair, {first} first"),
            (second, CASE_N, CASE_N, f"{second}'s figures"),
            (second, large, large, f"{second}'s figures; {large} pair, {second} first"),
            (first, large, f"{large}_after_{second}", f"{large} pair, {second} first")]


def order_difference(one, other):
    """How far apart the ratios of a pair's two orders are: the larger over the smaller, minus 1."""
    return max(one, other) / min(one, other) - 1


def order_mark(one, other):
    """" [order differs: ...]" when the larger ratio is more than the smaller times 1 + ORDER_TOLERANCE, else "". """
    if max(one, other) <= min(one, other) * (1 + ORDER_TOLERANCE):
        return ""
    return (f" [order differs: the two orders' ratios are {100 * order_difference(one, other):.1f}% apart, more than "
            f"{100 * ORDER_TOLERANCE:g}%]")


def run_order_line(backends):
    return ("run order (one after the other, each after its device check): "
            + ", ".join(f"{index} {backend} {case} ({use})"
                        for index, (backend, case, _, use) in enumerate(schedule(*backends), 1)))


def cross_report(backends, runs):
    """The lines that compare two backends ({(backend, directory name): (timing, path)}, the runs of schedule() that
    were had): CASE_N not compared; for LARGE_CASE, each order's pair (the two medians, the ratio of the second backend
    named over the first, each run's "comparable" as written, the clocks side by side, the marks), the card state of
    each pair's second run (the first runs' are in the backends' reports), and the order line: both ratios, how far
    apart they are, each backend's median when it went first and when it went later, and the order mark. No mean of
    the two orders is made. A pair whose runs were not all had is said not to be compared."""
    first, second = backends
    large = LARGE_CASE
    lines = [f"backends compared, {first} | {second}: {OP} {VARIANT}, only on the large performance case {large}, "
             f"ratio median_ms({second}) / median_ms({first}) in both orders",
             "in each pair the second run starts on a card the first has just used; the two orders show what that "
             "does (no record holds the state a run began in: a card-state line's \"before\" is the sample after the "
             "warm-up and the lead-in)",
             f"{CASE_N}: backends not compared: not a large performance case"]
    ratios, medians = {}, {}
    for leader in backends:
        names = {first: large if leader == first else f"{large}_after_{second}",
                 second: large if leader == second else f"{large}_after_{first}"}
        label = f"{large}, {leader} first"
        had = {backend: runs.get((backend, names[backend])) for backend in backends}
        if any(run is None for run in had.values()):
            lines.append(f"{label}: not compared: a run of the pair was not had")
            continue
        a, b = had[first][0], had[second][0]
        found = {first: a, second: b}
        not_comparable = [backend for backend, timing in found.items() if timing.get("comparable", ABSENT) is not True]
        marks = f" [from runs that are not comparable: {', '.join(not_comparable)}]" if not_comparable else ""
        marks += pair_mark(first, a.get("power_state"), second, b.get("power_state"))
        ratios[leader] = b["median_ms"] / a["median_ms"]
        for backend in backends:
            medians.setdefault(backend, {})["first" if backend == leader else "later"] = found[backend]["median_ms"]
        later = second if leader == first else first
        later_name = names[later]
        lines += [f"{label}: median_ms {a['median_ms']:.{DIGITS}f} | {b['median_ms']:.{DIGITS}f}, ratio "
                  f"{ratios[leader]:.{DIGITS}f}{marks}; comparable {json.dumps(a.get('comparable'))} | "
                  f"{json.dumps(b.get('comparable'))}",
                  pair_line(f"  {large} clocks, {leader} first", first, a.get("power_state"), second,
                            b.get("power_state")),
                  f"  read {later} {later_name}: {had[later][1]}",
                  "  " + state_line(f"{later} {later_name}", found[later].get("power_state"),
                                    found[later].get("comparable", ABSENT))]
    if len(ratios) == 2:
        one, other = ratios[first], ratios[second]
        lines.append(f"{large} order: ratio {one:.{DIGITS}f} ({first} first) | {other:.{DIGITS}f} ({second} first), "
                     f"{100 * order_difference(one, other):.1f}% apart; median_ms first | later: "
                     + "; ".join(f"{backend} {medians[backend]['first']:.{DIGITS}f} | "
                                 f"{medians[backend]['later']:.{DIGITS}f}" for backend in backends)
                     + order_mark(one, other))
    else:
        lines.append(f"{large} order: not compared: a pair was not measured")
    return lines


def compare(backends, prepared):
    """The runs of schedule(), one after the other, each after its device check: (the lines to print, the CheckError
    that stopped them or None). The lines are the run order, the report of each backend whose two runs were had, and
    the comparison of what was had; empty when no backend's two runs were."""
    runs, error, fresh = {}, None, set()
    for index, (backend, case, name, _) in enumerate(schedule(*backends), 1):
        runner, case_dirs, own = prepared[backend]
        try:
            runs[(backend, name)] = run_one(backend, runner, case_dirs[case], own, name, backend not in fresh,
                                            shown=f"run {index}, {backend} {name}")
        except CheckError as stopped:
            error = stopped
            break
        fresh.add(backend)
    lines = []
    for backend in backends:
        if (backend, CASE_N) in runs and (backend, CASE_4N) in runs:
            timings = {case: runs[(backend, case)][0] for case in (CASE_N, CASE_4N)}
            paths = {case: runs[(backend, case)][1] for case in (CASE_N, CASE_4N)}
            lines += report(backend, timings[CASE_N].get("timer"), paths, figures(timings))
    if not lines:
        return [], error
    return [run_order_line(backends), *lines, *cross_report(backends, runs)], error


def main(argv=None):
    parser = argparse.ArgumentParser(description="The timer check: three figures from op00_saxpy naive on N and 4N; "
                                                 "given two backends, their runs compared as well.")
    parser.add_argument("backends", nargs="+", choices=BACKENDS, metavar="BACKEND",
                        help="cuda, vk or tt; a second one compares the two")
    parser.add_argument("--build-dir", action="append", default=None,
                        help="the runner is DIR/bin/bk_<backend>: once for every backend, or once per backend in "
                             "their order")
    parser.add_argument("--cases-dir", default=None, help="the cases (default: $BK_CASES_DIR, else cases/)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT), help="the runs' outputs (default: out/timer_check)")
    arguments = parser.parse_args(argv)
    backends = arguments.backends
    if len(backends) > 2 or len(set(backends)) != len(backends):
        parser.error("one backend, or two different ones to compare")
    build_dirs = arguments.build_dir or [None]
    if len(build_dirs) not in (1, len(backends)):
        parser.error(f"--build-dir is given {len(build_dirs)} times: give it once, for every backend, or once per "
                     "backend in their order")
    build_dirs = build_dirs * len(backends) if len(build_dirs) == 1 else build_dirs
    try:
        cases = cases_dir(arguments.cases_dir)
        prepared = {backend: prepare_backend(backend, build_dir, cases, Path(arguments.out_dir))
                    for backend, build_dir in zip(backends, build_dirs)}
        if len(backends) == 1:
            (backend,) = backends
            timer, paths, timings = run_backend(backend, *prepared[backend])
            lines, error = report(backend, timer, paths, figures(timings)), None
        else:
            lines, error = compare(backends, prepared)
    except CheckError as stopped:
        lines, error = [], stopped
    if lines:  # what was measured, also when a later run failed
        print("\n".join(lines))
    if error is not None:
        print(f"timer_check: {error}", file=sys.stderr)
        if lines:
            print("timer_check: the figures above are those measured before; the pairs and order said not compared "
                  "above were not compared", file=sys.stderr)
        return EXIT_NOT_MEASURED
    return EXIT_PRINTED


if __name__ == "__main__":
    sys.exit(main())
