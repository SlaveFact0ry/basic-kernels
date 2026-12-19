"""Every timing.json under a directory in one table: one row per file, as the file records it.

Usage: uv run python scripts/timing_table.py [DIR]

    DIR   where to look, default out/: every file named timing.json below it; a symbolic link (to a directory or to a
          file) is not followed, and a timing.json that is one gets a row saying so

Prints "#" lines (the directory read, the number of files, and the table's two rules), the column names and one row per
file, sorted by its path from DIR, the columns separated by tabs:

    path, backend, op, variant, case, timer, warmup    as recorded
    iters                                              the number of values in iters_ms
    median_ms, host_wall_ms                            Python's repr of the recorded number (no rounding), or null
    measure, comparable                                the JSON value as recorded (true, false), "-" when the file has
                                                       no such key (bk_tt's runs and runs that time nothing have none:
                                                       CONTEXT §7); an absent key is never shown as false
    mem_clock_mhz, core_clock_mhz                      power_state's lowest-highest over the samples that count, each
                                                       as recorded (null when none counts), "-" without power_state
    reason                                             power_state's reason and processes_reason, "; " between them,
                                                       "-" when neither is there
    processes                                          power_state's processes_before and processes_after as one line
                                                       of JSON, "-" when the file records none
    spec                                               bk_vk's spec as one line of JSON, "-" for the other runners

Each row is one run: no run is left out (a run that is not comparable among them), no time is rounded or averaged, and
no two rows are combined. The table makes no figure that compares two runs (no ratio, no pair line or mark):
backends are compared only by scripts/timer_check.py, on large performance cases, each pair measured in both orders.
A file that cannot be read (not JSON, not an object, a key of tests/conftest.py's TIMING_KEYS missing) still gets its
row, with the reason in the reason column and "-" elsewhere. Reads files only: no device, nothing written.

Exit status: 0 every file was read; 1 a file could not be read (its row says why; every row is still printed); 2 a usage
error (DIR is not a directory).
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
# The keys every timing.json has (CONTEXT §7; tests/conftest.py's TIMING_KEYS, which the runners' tests hold them to).
TIMING_KEYS = ("backend", "op", "variant", "case", "timer", "warmup", "iters_ms", "median_ms", "host_wall_ms")
COLUMNS = ("path", "backend", "op", "variant", "case", "timer", "warmup", "iters", "median_ms", "host_wall_ms",
           "measure", "comparable", "mem_clock_mhz", "core_clock_mhz", "reason", "processes", "spec")
ABSENT = "-"
EXIT_READ, EXIT_UNREADABLE, EXIT_USAGE = 0, 1, 2


def timing_files(directory):
    """Every timing.json below directory, symbolic links not followed (a link named timing.json is listed, not read):
    paths relative to directory, sorted."""
    found = []
    for root, _, files in os.walk(directory, followlinks=False):
        found += [Path(root, name).relative_to(directory) for name in files if name == "timing.json"]
    return sorted(found, key=str)


def _json(value):
    return json.dumps(value, separators=(",", ":"))


def _number(value):
    """A recorded time as Python prints it: repr of the float or int read, null for null."""
    if value is None:
        return "null"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return repr(value)
    return _json(value)


def _clock_range(power, kind):
    if not isinstance(power, dict):
        return ABSENT
    return f"{_json(power.get(f'{kind}_clock_mhz_min'))}-{_json(power.get(f'{kind}_clock_mhz_max'))}"


def row(path, timing):
    """The table's cells for one parsed timing.json (a dict with every key of TIMING_KEYS)."""
    power = timing.get("power_state")
    reasons = [power.get(key) for key in ("reason", "processes_reason")] if isinstance(power, dict) else []
    reasons = [str(reason) for reason in reasons if reason is not None]
    processes = ABSENT
    if isinstance(power, dict) and ("processes_before" in power or "processes_after" in power):
        processes = _json({"before": power.get("processes_before"), "after": power.get("processes_after")})
    iters = timing["iters_ms"]
    return [str(path), *(str(timing[key]) for key in ("backend", "op", "variant", "case", "timer")),
            _json(timing["warmup"]), str(len(iters)) if isinstance(iters, list) else _json(iters),
            _number(timing["median_ms"]), _number(timing["host_wall_ms"]),
            *(_json(timing[key]) if key in timing else ABSENT for key in ("measure", "comparable")),
            _clock_range(power, "mem"), _clock_range(power, "core"),
            "; ".join(reasons) if reasons else ABSENT, processes,
            _json(timing["spec"]) if "spec" in timing else ABSENT]


def unreadable_row(path, why):
    return [str(path), *([ABSENT] * (COLUMNS.index("reason") - 1)), f"unreadable: {why}", ABSENT, ABSENT]


def read(path):
    """(the parsed timing.json, None), or (None, why it cannot be read)."""
    if path.is_symlink():
        return None, "a symbolic link, not followed"
    try:
        timing = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, f"{type(error).__name__}: {error}"
    if not isinstance(timing, dict):
        return None, f"not a JSON object but {type(timing).__name__}"
    missing = [key for key in TIMING_KEYS if key not in timing]
    if missing:
        return None, f"no {', '.join(missing)} (CONTEXT §7)"
    return timing, None


def table(directory):
    """(the lines to print, whether every file was read)."""
    files = timing_files(directory)
    rows, every = [], True
    for relative in files:
        timing, why = read(directory / relative)
        rows.append(row(relative, timing) if why is None else unreadable_row(relative, why))
        every = every and why is None
    shown = directory.resolve()
    shown = shown.relative_to(REPOSITORY) if shown.is_relative_to(REPOSITORY) else shown
    lines = [f"# timing_table: {shown}: {len(files)} timing.json file(s)",
             "# each row is one run as its timing.json records it: no run is left out, no time is rounded or averaged",
             "# backends are compared only by scripts/timer_check.py on large performance cases, each pair measured in "
             "both orders",
             "\t".join(COLUMNS), *("\t".join(cells) for cells in rows)]
    return lines, every


def main(argv=None):
    parser = argparse.ArgumentParser(description="Every timing.json under DIR in one table, one row per file.")
    parser.add_argument("directory", nargs="?", default="out", metavar="DIR", help="default out/")
    arguments = parser.parse_args(argv)
    directory = Path(arguments.directory)
    if not directory.is_dir():
        print(f"timing_table: {directory} is not a directory", file=sys.stderr)
        return EXIT_USAGE
    lines, every = table(directory)
    print("\n".join(lines))
    if not every:
        print("timing_table: a timing.json could not be read: its row says why", file=sys.stderr)
    return EXIT_READ if every else EXIT_UNREADABLE


if __name__ == "__main__":
    sys.exit(main())
