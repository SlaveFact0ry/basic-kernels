"""One timed run of a bk_tt kernel variant, and the device profiler's record of it summarised per program: the TT
counterpart of scripts/profile_cuda.sh. A device command: start it through the wrapper, which checks the p150a first,

    uv run python scripts/with_device.py tt --wait 30 -- \\
        uv run python scripts/profile_tt.py op00_saxpy naive cases/op00_saxpy/n1x

and the script checks the device again itself right before its run (scripts/device_check.py's check_backends, through
scripts/timer_check.py's device_available, as scripts/timer_check.py does). Never put the wrapper in a pipeline or
before `&&` (the wrapper's docstring says why: a pipeline loses its verdict, and a command after `&&` starts with no
check of its own).

Usage: profile_tt.py [--build-dir DIR] [--out-dir DIR] [--warmup N] [--iters N] OP VARIANT CASE_DIR

    --build-dir  the runner is DIR/bin/bk_tt; without it $BK_BUILD_DIR/bin/bk_tt, else build/tt/bin/bk_tt (the tests'
                 rule: scripts/timer_check.py's runner_path, called here)
    --out-dir    default out/profile_tt: everything goes to <out-dir>/OP/VARIANT/<case>/, the case being CASE_DIR's last
                 component: the run's output in run/ (timing.json, the outputs, and tt_profiler/, the TT runtime's files
                 of the run that bk_tt keeps), what bk_tt printed in bk_tt.log, and the derived case in bf16_cases/. The
                 script marks that directory as its own (MARKER) and empties only a directory with that mark, or an
                 empty one, before it runs again; a directory that holds files and no mark, or is not a directory of
                 its own (a symbolic link, a file), is refused, exit 1, nothing deleted or made. So is a path to it that
                 cannot be used (scripts/timer_check.py's refuse_unusable and refuse_unwritable, called here).
    --warmup     the untimed launches before the timed ones, default 10 (the runner's default, at least 0)
    --iters      the timed launches, default 100 (the runner's default, at least 1); bk_tt refuses a run whose
                 programs times its launches exceed 1000

The case. A variant that registers Float16_b inputs refuses values that bfloat16 does not represent, so it runs on the
derived case of CASE_DIR: ref/bf16_case.py's, made from `bk_tt describe OP --variant VARIANT` (its Float16_b inputs
rounded once, the reference recomputed from them), as the tests and scripts/timer_check.py run it, written under
bf16_cases/. Any other variant runs on CASE_DIR itself. The output names the case that was run.

The run: `bk_tt run OP --variant VARIANT --case <the case> --out <dir>/run --warmup N --iters N`. bk_tt has no
measurement mode and records no card state, so none is asked for. Its timer is the device profiler, on in every timed
kernel run: this run is timed as any bk_tt run is, but it is one run made to read the profiler's record, not a time to
compare (the output says so); times are compared by scripts/timer_check.py.

The record: <dir>/run/tt_profiler/.logs/cpp_device_perf_report.csv, one row per program per launch, appended each time
bk_tt reads the profiler, which it does after every launch, the warm-up launches included: the rows of launch k (from
0) are rows k * P to k * P + P - 1, P the programs, in the order of GLOBAL CALL COUNT, the column that tells the
programs apart (the program's runtime id shifted left by 10 bits, the device id in the low 10: bk_tt gives the programs
of the op body the runtime ids 1, 2, ... in the order the host file adds them, so 1024, 2048, ... on device 0). The
first warm-up launches (timing.json's "warmup") are left out of every figure; the timed ones follow, one per value of
timing.json's iters_ms. The chip frequency is on the first line of profile_log_device.csv next to the record
("CHIP_FREQ[MHz]": the AI clock when the profiler started, with which it turns cycles into ns), printed as it stands.

Printed: the case run, the command, bk_tt's output, the shape of the record (rows, programs, launches), the chip
frequency; per program its warm-up and timed launches and the min / median / max over the timed launches of its DEVICE
KERNEL DURATION [ns] and of each RISC's own column that has values (RISC_COLUMN: DEVICE BRISC, NCRISC, TRISC0, TRISC1,
TRISC2 and ERISC KERNEL DURATION [ns]; the QUASAR columns are another architecture's analyses, and on this card
QUASAR_NEO_TRISC spans the three TRISCs, so they are left out); one line defining TT's device time (DEFINITION); the
comparison with timing.json; and what the run is not.

The comparison. bk_tt's device time of a launch, its value in iters_ms, is its programs' DEVICE KERNEL DURATION [ns]
added as doubles and divided by 1e6 (backends/tt/iterations.cpp, profiled_ms), and timing.json holds the shortest text
that reads back as the same double (common/src/timer.cpp). The durations are integers far below 2**53, so their sum is
exact in any order, and the script's sum / 1e6 is the same correctly rounded division: each timed launch's sum / 1e6
is compared with its iters_ms by == (no tolerance), and one line says how many of the timed launches are equal
("equal to timing.json iters_ms: 100 of 100"). When one is not, the first such launch is printed with both values and
the exit status is 1.

Exit status: 0 summarised, every timed launch equal; 1 the runner or the case is missing, the output directory is
refused, the case cannot be derived, `describe` or the run failed (its command, exit status and last stderr lines are
printed), the record is missing or not as described above, or a timed launch is not equal; 2 a usage error; 75 the
device was not available (the check's lines are printed; nothing ran).
"""

import argparse
import csv
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))  # ref/, for the derived case
sys.path.insert(0, str(REPOSITORY / "scripts"))  # scripts/timer_check.py, whose rules this script calls
import timer_check  # noqa: E402
from ref.bf16_case import Bf16CaseError, DerivedCases, parse_description  # noqa: E402

BACKEND = "tt"
DEFAULT_OUT = REPOSITORY / "out" / "profile_tt"
MARKER = ".profile_tt"  # in <out-dir>/OP/VARIANT/<case>: the directory was made by this script
RUN, LOG, DERIVED = "run", "bk_tt.log", "bf16_cases"
RECORD = Path("tt_profiler") / ".logs" / "cpp_device_perf_report.csv"
DEVICE_LOG = Path("tt_profiler") / ".logs" / "profile_log_device.csv"
TIMER = "tt_device_profiler"
PROGRAM_COLUMN = "GLOBAL CALL COUNT"
DURATION_COLUMN = "DEVICE KERNEL DURATION [ns]"
RISC_COLUMN = re.compile(r"DEVICE (BRISC|NCRISC|TRISC[0-2]|ERISC) KERNEL DURATION \[ns\]")
CHIP_FREQ = re.compile(r"CHIP_FREQ\[MHz\]: *([^,]*)")
DEVICE_ID_BITS = 10  # GLOBAL CALL COUNT = runtime id << 10 | device id
NAME = re.compile(r"[A-Za-z0-9_]+")
WARMUP, ITERS = timer_check.WARMUP, timer_check.ITERS
RUN_TIMEOUT_S = timer_check.RUN_TIMEOUT_S
STDERR_TAIL_LINES = timer_check.STDERR_TAIL_LINES

DEFINITION = (f"TT device time (timing.json iters_ms, one value per timed launch): the sum over the op's programs of "
              f"the device profiler's {DURATION_COLUMN}, each from its first kernel's start to its last kernel's end "
              f"over all of the program's cores; the dispatch, the time between programs and the profiler's read "
              f"(outside the timers) are not in it")
NO_STATE = ("bk_tt has no measurement mode and records no card state (its timing.json has neither \"measure\" nor "
            "power_state nor \"comparable\"): none was asked for")
NOT_COMPARED = ("not a time to compare: one run made to read the device profiler's record (bk_tt's timer, on in every "
                "timed kernel run); times are compared by scripts/timer_check.py")

EXIT_SUMMARISED = 0
EXIT_FAILED = 1
EXIT_NOT_AVAILABLE = 75  # as scripts/with_device.py and scripts/profile_cuda.sh: nothing ran, try again later

CheckError = timer_check.CheckError


class NotAvailable(Exception):
    """The device check said the card is not available; the message is the check's lines."""


def shown(path):
    """A path as printed: from the repository when it is inside it."""
    path = Path(path).absolute()
    return str(path.relative_to(REPOSITORY)) if path.is_relative_to(REPOSITORY) else str(path)


def say(line=""):
    print(line, flush=True)


def device_available():
    """The device check of tt right before the run: scripts/timer_check.py's device_available, which runs
    scripts/device_check.py's check_backends(["tt"]), the check scripts/with_device.py runs. (available, its lines)."""
    return timer_check.device_available(BACKEND)


def refuse_foreign(own):
    """CheckError if own (<out-dir>/OP/VARIANT/<case>) is there and is not this script's to write into: not a directory
    of its own (a symbolic link, a file), or holding files without MARKER (scripts/timer_check.py's refuse_foreign, with
    this script's mark). Nothing is changed."""
    if own.is_symlink() or (own.exists() and not own.is_dir()):
        raise CheckError(f"{shown(own)} is not a directory of its own (a symbolic link or a file): refused, nothing "
                         f"deleted")
    if own.is_dir() and not (own / MARKER).is_file() and any(own.iterdir()):
        raise CheckError(f"{shown(own)} holds files and no {MARKER} (not this script's): refused, nothing deleted")


def prepare_own(own):
    """own emptied but for MARKER (made, with MARKER, when it is not there), and an empty run directory in it."""
    own.mkdir(parents=True, exist_ok=True)
    for entry in own.iterdir():
        if entry.name == MARKER:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    (own / MARKER).write_text("written by scripts/profile_tt.py, which empties this directory (all but this file) "
                              "before it runs again\n")
    (own / RUN).mkdir()


def describe(runner, op, variant):
    """{key: value} of `bk_tt describe op --variant variant`; CheckError when it cannot be had."""
    command = [str(runner), "describe", op, "--variant", variant]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=RUN_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CheckError(f"`{shown_command(command)}` did not run to its end: {error}") from error
    if done.returncode != 0:
        raise CheckError(f"`{shown_command(command)}` exited {done.returncode}: {done.stderr.strip()}")
    try:
        return parse_description(done.stdout)
    except ValueError as error:
        raise CheckError(f"`{shown_command(command)}` printed what is not a description: {error}") from error


def case_to_run(case_dir, description, own):
    """(the case directory to run, the line that says which it is): the derived case of case_dir under own/DERIVED
    (ref/bf16_case.py) for a variant with Float16_b inputs, else case_dir itself; CheckError when it cannot be made."""
    try:
        derived = DerivedCases(own / DERIVED).case_for(case_dir, description)
    except (Bf16CaseError, OSError, ValueError) as error:
        raise CheckError(f"the derived case of {shown(case_dir)} cannot be made: {error}") from error
    if derived is None:
        return case_dir, f"case run: {shown(case_dir)} (the case itself: the variant has no Float16_b input)"
    return derived.path, (f"case run: {shown(derived.path)}, the derived case of {shown(case_dir)} (ref/bf16_case.py: "
                          f"{', '.join(derived.plan.inputs)} rounded to bfloat16, the Float16_b inputs of `bk_tt "
                          f"describe`, and the reference recomputed from them)")


def shown_command(command):
    return " ".join(shown(word) if Path(word).is_absolute() else word for word in map(str, command))


def run(runner, op, variant, case, out, warmup, iters, log):
    """bk_tt's run into out, what it printed written to log; (the command, its output lines). CheckError with the
    command, its exit status and its last stderr lines when it fails."""
    command = [str(runner), "run", op, "--variant", variant, "--case", str(case), "--out", str(out),
               "--warmup", str(warmup), "--iters", str(iters)]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=RUN_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CheckError(f"`{shown_command(command)}` did not run to its end: {error}") from error
    log.write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        tail = "\n".join(f"    {line}" for line in done.stderr.splitlines()[-STDERR_TAIL_LINES:])
        raise CheckError(f"`{shown_command(command)}` exited {done.returncode} (all it printed: {shown(log)})\n{tail}")
    return command, (done.stdout + done.stderr).splitlines()


def read_timing(path, warmup, iters):
    """(warmup, iters_ms) of the run's timing.json; CheckError when it is not a timed run of warmup and iters launches
    by the device profiler."""
    try:
        timing = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise CheckError(f"{shown(path)} cannot be read: {error}") from error
    if timing.get("timer") != TIMER:
        raise CheckError(f"{shown(path)}: timer {timing.get('timer')!r}, not {TIMER}: the run timed nothing, so the "
                         f"device profiler kept no record (only a kernel variant's run is timed)")
    times = timing.get("iters_ms")
    listed = isinstance(times, list) and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                                             for value in times)
    if timing.get("warmup") != warmup or not listed or len(times) != iters:
        found = f"{len(times)} values" if listed else repr(times)
        raise CheckError(f"{shown(path)} does not record {warmup} warm-up launches and {iters} timed ones: warmup "
                         f"{timing.get('warmup')!r}, iters_ms {found}")
    return timing["warmup"], times


def _integer(text, what):
    try:
        return int(text)
    except (TypeError, ValueError):
        raise CheckError(f"{what}: {text!r} is not an integer") from None


def read_record(path):
    """(header, rows as {column: text}) of the profiler's record; CheckError when it cannot be read or lacks the
    program column or the duration column."""
    try:
        with open(path, newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            header = list(reader.fieldnames or [])
    except (OSError, csv.Error, UnicodeDecodeError) as error:
        raise CheckError(f"the device profiler's record {shown(path)} cannot be read: {error}") from error
    missing = [column for column in (PROGRAM_COLUMN, DURATION_COLUMN) if column not in header]
    if missing:
        raise CheckError(f"{shown(path)} has no column {' or '.join(map(repr, missing))}")
    return header, rows


def chip_frequency(path):
    """(the CHIP_FREQ[MHz] value as written, the first line) of profile_log_device.csv; CheckError when it is
    missing."""
    try:
        with open(path) as file:
            first = file.readline().rstrip("\n")
    except (OSError, UnicodeDecodeError) as error:
        raise CheckError(f"{shown(path)} cannot be read: {error}") from error
    found = CHIP_FREQ.search(first)
    if found is None:
        raise CheckError(f"{shown(path)}: its first line has no CHIP_FREQ[MHz]: {first!r}")
    return found.group(1).strip(), first


def launches(rows, warmup, iters, path):
    """The record cut into its launches: (the programs' GLOBAL CALL COUNT values, sorted; one list of rows per launch,
    in launch order, each its programs' rows in that order). CheckError when it is not warmup + iters launches of the
    same programs, each launch's rows in GLOBAL CALL COUNT order."""
    calls = [_integer(row[PROGRAM_COLUMN], f"{shown(path)} row {number}, {PROGRAM_COLUMN}")
             for number, row in enumerate(rows, 1)]
    programs = sorted(set(calls))
    count = warmup + iters
    if not programs or len(rows) != count * len(programs):
        raise CheckError(f"{shown(path)} has {len(rows)} rows of {len(programs)} program(s), not {count} launches "
                         f"({warmup} warm-up, {iters} timed: timing.json) of each")
    width = len(programs)
    for launch in range(count):
        found = calls[launch * width:(launch + 1) * width]
        if found != programs:
            raise CheckError(f"{shown(path)}: launch {launch + 1}'s rows ({launch * width + 1} to "
                             f"{(launch + 1) * width}) are of {PROGRAM_COLUMN} {found}, not {programs} in order")
    return programs, [rows[launch * width:(launch + 1) * width] for launch in range(count)]


def number(value):
    """An integer as it is, a median halfway between two integers to its one decimal."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def spread(values):
    return " / ".join(number(value) for value in (min(values), statistics.median(values), max(values)))


def program_lines(header, programs, blocks, warmup, path):
    """Per program: its launches and the min / median / max over the timed ones of DURATION_COLUMN and of each
    RISC_COLUMN that has values."""
    timed = blocks[warmup:]
    columns = [column for column in header if RISC_COLUMN.fullmatch(column)]
    lines = []
    for index, call in enumerate(programs):
        durations = [_integer(block[index][DURATION_COLUMN], f"{shown(path)}, {DURATION_COLUMN} of {PROGRAM_COLUMN} "
                                                             f"{call}") for block in timed]
        lines.append(f"program {index + 1} ({PROGRAM_COLUMN} {call}: runtime id {call >> DEVICE_ID_BITS}, device "
                     f"{call & ((1 << DEVICE_ID_BITS) - 1)}): {warmup} warm-up launches, {len(timed)} timed; "
                     f"{DURATION_COLUMN} over the timed, min / median / max: {spread(durations)}")
        risc = []
        for column in columns:
            name = RISC_COLUMN.fullmatch(column).group(1)
            texts = [block[index][column] for block in timed]
            values = [_integer(text, f"{shown(path)}, {column} of {PROGRAM_COLUMN} {call}") for text in texts if text]
            if not values:
                risc.append(f"{name} no value")
                continue
            some = "" if len(values) == len(texts) else f" (in {len(values)} of the {len(texts)} launches)"
            risc.append(f"{name} {spread(values)}{some}")
        if risc:
            lines.append("  per RISC (DEVICE <RISC> KERNEL DURATION [ns]) over the timed, min / median / max: "
                         + "; ".join(risc))
    return lines


def comparison(programs, blocks, warmup, iters_ms, path):
    """(the lines comparing each timed launch's sum of DURATION_COLUMN / 1e6 with its iters_ms, whether every one is
    equal)."""
    sums = [sum(_integer(row[DURATION_COLUMN], f"{shown(path)}, {DURATION_COLUMN}") for row in block)
            for block in blocks[warmup:]]
    equal = [total / 1e6 == ms for total, ms in zip(sums, iters_ms)]
    lines = [f"equal to timing.json iters_ms: {sum(equal)} of {len(equal)} (each timed launch's {DURATION_COLUMN} "
             f"summed over its {len(programs)} program(s), divided by 1e6, compared with ==)"]
    first = next((index for index, same in enumerate(equal) if not same), None)
    if first is not None:
        lines.append(f"not equal: first at timed launch {first + 1} (launch {warmup + first + 1} of {len(blocks)}): "
                     f"the programs' sum {sums[first]} ns / 1e6 = {sums[first] / 1e6!r}, iters_ms "
                     f"{iters_ms[first]!r}")
    return lines, first is None


def profile(arguments):
    """The run and its summary, printed as they come; True when every timed launch is equal. CheckError or
    NotAvailable when it stops."""
    op, variant, warmup, iters = arguments.op, arguments.variant, arguments.warmup, arguments.iters
    case_dir = Path(arguments.case_dir).absolute()
    own = Path(arguments.out_dir).absolute() / op / variant / case_dir.name
    runner = timer_check.runner_path(BACKEND, arguments.build_dir)
    if not runner.is_file():
        raise CheckError(f"runner {shown(runner)} is missing (cmake --preset tt && cmake --build --preset tt, or "
                         f"--build-dir or ${timer_check.BUILD_DIR_VARIABLE})")
    if not (case_dir / "manifest.json").is_file():
        raise CheckError(f"{shown(case_dir)} is not a case directory (no manifest.json)")
    refuse_foreign(own)
    timer_check.refuse_unusable(own)
    timer_check.refuse_unwritable(own)

    available, check = device_available()
    if not available:
        raise NotAvailable(check)
    try:
        prepare_own(own)
    except OSError as error:  # changed since the checks above, or a failure they cannot see (a full disk)
        raise CheckError(f"{shown(own)} cannot be written: {error}") from error
    say(f"profile_tt: {op} {variant} on {shown(case_dir)}, --warmup {warmup} --iters {iters}")
    case, line = case_to_run(case_dir, describe(runner, op, variant), own)
    say(line)
    say(NO_STATE)
    out, log = own / RUN, own / LOG
    command, printed = run(runner, op, variant, case, out, warmup, iters, log)
    say(f"command: {shown_command(command)}")
    say(f"bk_tt's output ({shown(log)}): " + ("none" if not printed else f"{len(printed)} line(s)"))
    for printed_line in printed:
        say(f"  {printed_line}")

    timing_path = out / "timing.json"
    warmup, iters_ms = read_timing(timing_path, warmup, iters)
    say(f"timing.json: {shown(timing_path)}, timer {TIMER}, warmup {warmup}, {len(iters_ms)} iters_ms")
    header, rows = read_record(out / RECORD)
    programs, blocks = launches(rows, warmup, len(iters_ms), out / RECORD)
    frequency, first_line = chip_frequency(out / DEVICE_LOG)
    say(f"profiler record: {shown(out / RECORD)}: {len(rows)} rows, {len(programs)} program(s) x {len(blocks)} "
        f"launches ({warmup} warm-up, {len(iters_ms)} timed)")
    say(f"chip frequency: CHIP_FREQ[MHz] {frequency} (the first line of {shown(out / DEVICE_LOG)}: {first_line!r})")
    for program_line in program_lines(header, programs, blocks, warmup, out / RECORD):
        say(program_line)
    say(DEFINITION)
    lines, equal = comparison(programs, blocks, warmup, iters_ms, out / RECORD)
    for compared in lines:
        say(compared)
    say(NOT_COMPARED)
    return equal


def main(argv=None):
    parser = argparse.ArgumentParser(prog="profile_tt.py",
                                     description="One timed bk_tt run and its device profiler record, per program.")
    parser.add_argument("op", metavar="OP")
    parser.add_argument("variant", metavar="VARIANT")
    parser.add_argument("case_dir", metavar="CASE_DIR")
    parser.add_argument("--build-dir", default=None, help="the runner is DIR/bin/bk_tt")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT), help="default: out/profile_tt")
    parser.add_argument("--warmup", type=int, default=WARMUP, help=f"default {WARMUP}, at least 0")
    parser.add_argument("--iters", type=int, default=ITERS, help=f"default {ITERS}, at least 1")
    arguments = parser.parse_args(argv)
    for name in (arguments.op, arguments.variant):
        if not NAME.fullmatch(name):
            parser.error(f"{name!r} is not an op or variant name (letters, digits, _)")
    if arguments.warmup < 0 or arguments.iters < 1:
        parser.error("--warmup must be 0 or more and --iters 1 or more")
    try:
        equal = profile(arguments)
    except NotAvailable as busy:
        print(f"{busy}\nprofile_tt: the device was not available: nothing ran", file=sys.stderr)
        return EXIT_NOT_AVAILABLE
    except CheckError as error:
        print(f"profile_tt: {error}", file=sys.stderr)
        return EXIT_FAILED
    if not equal:
        print("profile_tt: a timed launch's sum is not its iters_ms (the line above)", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_SUMMARISED


if __name__ == "__main__":
    sys.exit(main())
