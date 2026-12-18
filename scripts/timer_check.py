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
lead-in before the first launch (its outcome and length) and the stretches of the runner's busy work, and the reason
when the state at the timed launches was not observed; or that the run recorded none. "comparable" certifies the
memory clock only: the SM clocks are shown beside it because a kernel bound by arithmetic can still differ between
two comparable backends. A figure from a run whose "comparable" is not true is marked "[not comparable]" (the size
ratio names the runs), never dropped: it may have been measured at a lower memory clock than the reference state,
so it is not to be compared with one that was not. This is shown, not judged: the exit status does not depend on
it.

Usage: uv run python scripts/timer_check.py BACKEND [--build-dir DIR] [--cases-dir DIR] [--out-dir DIR]

    BACKEND      cuda, vk or tt
    --build-dir  the runner is DIR/bin/bk_<backend>; without it $BK_BUILD_DIR/bin/bk_<backend>, else
                 build/<preset>/bin/bk_<backend> (cuda: cuda, vk: vulkan, tt: tt): the tests' rule
                 (tests/conftest.py, runner_path), mirrored in runner_path below
    --cases-dir  the cases: without it $BK_CASES_DIR, else cases/ (tests/case_files.py, cases_dir)
    --out-dir    default out/timer_check: the runs write <out-dir>/<backend>/n1x/ and n4x/, making the directories
                 that are missing. The script marks <out-dir>/<backend> as its own (MARKER) and removes only those two
                 directories in it before it runs again. It refuses (exit 1, nothing deleted or made) a
                 <out-dir>/<backend> that holds files and no MARKER or is not a directory of its own, and an --out-dir
                 it cannot use: a part of its path that is not a directory (a file, a symbolic link to nothing) or
                 cannot be looked up (a symbolic link loop, a name too long), or a directory it would write in that
                 this user may not write in.

Before each of the two runs, scripts/device_check.py BACKEND (CONTEXT §1.7): when the device is not available, that
run and the ones after it are not started and the check's output is printed as the reason. (A missing runner or
case and a refused output directory are reported before the first check, as the tests do: a check that would
start nothing reads no device.) Each run is the runner's default, --warmup 10 --iters 100.

Exit status: 0 the figures were printed; 1 they were not: the device is busy or cannot be checked, the runner or a
case is missing, the output directory is refused, or a run failed (its command, exit code and last stderr lines are
printed).
"""

import argparse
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
DEVICE_CHECK = REPOSITORY / "scripts" / "device_check.py"
BACKENDS = ("cuda", "vk", "tt")
PRESETS = {"cuda": "cuda", "vk": "vulkan", "tt": "tt"}  # CMakePresets.json; tests/conftest.py, PRESETS
BUILD_DIR_VARIABLE = "BK_BUILD_DIR"
CASES_DIR_VARIABLE = "BK_CASES_DIR"
DEFAULT_OUT = REPOSITORY / "out" / "timer_check"
MARKER = ".timer_check"  # in <out-dir>/<backend>: the directory was made by this script

OP, VARIANT = "op00_saxpy", "naive"
CASE_N, CASE_4N = "n1x", "n4x"  # N and 4N elements (ref/case_spec.py, SAXPY_N)
WARMUP, ITERS = 10, 100  # the runner's defaults (CONTEXT §7)

DEVICE_CHECK_TIMEOUT_S = 300  # device_check.py runs up to three nvidia-smi queries of at most 30 s each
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
        comparable={case: timing.get("comparable", ABSENT) for case, timing in timings.items()})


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
    count (only the memory clock decides "comparable": bk/power_state.h), the card's maximum, the lead-in, and the
    reason when there is one."""
    if comparable is ABSENT:
        return f"card state, {case}: no \"comparable\" recorded (the run wrote no power_state)"
    head = f"card state, {case}: comparable {json.dumps(comparable)}"
    if not isinstance(power, dict):
        return f"{head}; power_state {json.dumps(power)}"
    reason = f"; {power['reason']}" if power.get("reason") is not None else ""
    return (f"{head}; before {_sample(power.get('before'))}, after {_sample(power.get('after'))}; over the "
            f"{power.get('counted')} of {power.get('samples')} samples that count, memory clock "
            f"{_range(power, 'mem')}, "
            f"SM clock {_range(power, 'core')}; card maximum {power.get('max_mem_clock_mhz')}/"
            f"{power.get('max_core_clock_mhz')} MHz, comparable from {power.get('min_mem_clock_ratio')} of the card's "
            f"maximum memory clock; lead-in {power.get('lead_in')} in {_seconds(power.get('lead_in_ms'))}, "
            f"{power.get('busy_stretches')} stretches of busy work{reason}")


def _seconds(ms):
    """A lead-in in milliseconds as seconds to 0.1, or as written when it is not a number."""
    return f"{ms / 1000:.1f} s" if isinstance(ms, (int, float)) and not isinstance(ms, bool) else json.dumps(ms)


def _not_comparable(found, case):
    return found.comparable[case] is not True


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
    return [f"timer check, {backend}: {OP} {VARIANT}, --warmup {WARMUP} --iters {ITERS}, timer {timer}",
            *(f"  read {case}: {path}" for case, path in paths.items()),
            *(state_line(case, found.power[case], found.comparable[case]) for case in found.comparable),
            f"size ratio, median_ms({CASE_4N}) / median_ms({CASE_N}): {found.ratio:.{DIGITS}f}{ratio_mark}",
            "device-to-wall difference, host_wall_ms - median_ms: " + per_case(found.wall_minus_device, ms.format),
            "iteration spread, iters_ms min / median / max: "
            + per_case(found.spread, lambda spread: " / ".join(ms.format(value) for value in spread)),
            "timer steps, finest difference between two iters_ms values; the two most frequent values: "
            + " | ".join(steps(case) for case in found.finest_step)]


def device_available(backend):
    """scripts/device_check.py BACKEND: (available, its output)."""
    try:
        done = subprocess.run([sys.executable, str(DEVICE_CHECK), backend], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=DEVICE_CHECK_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"scripts/device_check.py could not run: {error}"
    return done.returncode == 0, (done.stdout + done.stderr).rstrip()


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
    """own (<out-dir>/<backend>) with MARKER and without the case directories this run writes."""
    own.mkdir(parents=True, exist_ok=True)
    (own / MARKER).write_text(f"written by scripts/timer_check.py, which removes {CASE_N}/ and {CASE_4N}/ here "
                              f"before it runs again\n")
    for case in (CASE_N, CASE_4N):
        path = own / case
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def run_case(runner, case_dir, out):
    """One run of OP VARIANT on case_dir into out; CheckError with its command, exit code and stderr tail if it
    fails. Returns timing.json as a dict."""
    command = [str(runner), "run", OP, "--variant", VARIANT, "--case", str(case_dir), "--out", str(out),
               "--warmup", str(WARMUP), "--iters", str(ITERS)]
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


def check(backend, build_dir, cases, out_dir):
    """Run both cases and return the lines to print; CheckError when the figures cannot be had. out_dir is --out-dir
    as given: it is checked before it is resolved, as resolving follows the symbolic links that it refuses."""
    runner = runner_path(backend, build_dir)
    if not runner.is_file():
        raise CheckError(f"runner {runner} is missing (cmake --preset {PRESETS[backend]} && "
                         f"cmake --build --preset {PRESETS[backend]}, or --build-dir or ${BUILD_DIR_VARIABLE})")
    case_dirs = {case: cases / OP / case for case in (CASE_N, CASE_4N)}
    missing = [str(path) for path in case_dirs.values() if not path.is_dir()]
    if missing:
        raise CheckError(f"missing cases: {', '.join(missing)} (uv run python -m ref.dump --batch 100 --batch 128 "
                         f"--out cases, or --cases-dir or ${CASES_DIR_VARIABLE})")
    refuse_unusable(out_dir)
    own = out_dir.resolve() / backend
    refuse_foreign(own)
    refuse_unwritable(own)
    timings, paths = {}, {}
    for case, case_dir in case_dirs.items():
        available, output = device_available(backend)
        if not available:
            raise CheckError(f"the device is not available, so the run of {case} was not started (CONTEXT §1.7):\n"
                             f"{output}")
        out = own / case
        try:
            if not timings:
                prepare_own(own)
            out.mkdir()
        except OSError as error:  # changed since the checks above, or a failure they cannot see (a full disk)
            raise CheckError(f"{own} cannot be written: {error}") from error
        timings[case] = run_case(runner, case_dir, out)
        paths[case] = out / "timing.json"
    return report(backend, timings[CASE_N].get("timer"), paths, figures(timings))


def main(argv=None):
    parser = argparse.ArgumentParser(description="The timer check: three figures from op00_saxpy naive on N and 4N.")
    parser.add_argument("backend", choices=BACKENDS, help="cuda, vk or tt")
    parser.add_argument("--build-dir", default=None, help="the runner is DIR/bin/bk_<backend>")
    parser.add_argument("--cases-dir", default=None, help="the cases (default: $BK_CASES_DIR, else cases/)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT), help="the runs' outputs (default: out/timer_check)")
    arguments = parser.parse_args(argv)
    try:
        lines = check(arguments.backend, arguments.build_dir, cases_dir(arguments.cases_dir), Path(arguments.out_dir))
    except CheckError as error:
        print(f"timer_check: {error}", file=sys.stderr)
        return EXIT_NOT_MEASURED
    print("\n".join(lines))
    return EXIT_PRINTED


if __name__ == "__main__":
    sys.exit(main())
