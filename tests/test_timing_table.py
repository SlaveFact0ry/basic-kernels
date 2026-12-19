"""scripts/timing_table.py on hand-made timing.json files: one row per file, every value as recorded.

- Each file is one row, sorted by its path; the "#" lines, then the column names, then exactly one row per file.
- "comparable" and "measure" as written: true, false, or "-" when the file has no such key (bk_tt's form, and a run
  that times nothing) - never false for an absent key; a run that is not comparable keeps its row.
- median_ms and host_wall_ms are Python's repr of the recorded numbers (0.014336000196635723, 0.5118240000000001), null
  for null: nothing is rounded.
- A run that times nothing (timer "none") has its row; bk_vk's spec is one line of JSON; the clocks, the reasons and the
  processes as recorded.
- Two runs of the same backend, op, variant and case are two rows: nothing is averaged or combined, and no line holds a
  figure that compares runs (no mean, ratio or pair).
- A file that cannot be read (not JSON, not an object, a key missing) has its row with the reason, every other row is
  still printed, and the exit status is 1. A symbolic link is not followed. DIR that is not a directory: exit 2.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "scripts" / "timing_table.py"

DESKTOP = [{"name": "Xorg", "type": "graphics", "used_memory_mib": 167},
           {"name": "gnome-shell", "type": "graphics", "used_memory_mib": 9}]
POWER = {"reason": None, "max_mem_clock_mhz": 9751, "max_core_clock_mhz": 2100, "min_mem_clock_ratio": 0.97,
         "samples": 3, "counted": 3, "mem_clock_mhz_min": 9501, "mem_clock_mhz_max": 9751, "core_clock_mhz_min": 1695,
         "core_clock_mhz_max": 1695, "processes_before": DESKTOP, "processes_after": DESKTOP, "processes_reason": None}


def base(backend, op, variant, case, median, wall, timer="cudaEvent", **extra):
    return {"backend": backend, "op": op, "variant": variant, "case": case, "timer": timer, "warmup": 10,
            "iters_ms": [median, median], "median_ms": median, "host_wall_ms": wall, **extra}


# path from the directory: the timing.json written there
RUNS = {
    "cuda/op00_saxpy/naive/n1x/timing.json": base("cuda", "op00_saxpy", "naive", "n1x", 0.014336000196635723,
                                                  0.018736000000000003, measure=True, power_state=POWER,
                                                  comparable=True),
    "cuda/op00_saxpy/naive/n4x/timing.json": base("cuda", "op00_saxpy", "naive", "n4x", 0.063488, 0.0685,
                                                  measure=False, comparable=False, power_state={
                                                      **POWER, "reason": "the state was not observed: 3 of 3",
                                                      "mem_clock_mhz_min": None, "mem_clock_mhz_max": None,
                                                      "core_clock_mhz_min": None, "core_clock_mhz_max": None,
                                                      "processes_before": None, "processes_after": None}),
    "again/cuda/op00_saxpy/naive/n1x/timing.json": base("cuda", "op00_saxpy", "naive", "n1x", 0.0152, 0.0199,
                                                        measure=True, power_state={
                                                            **POWER, "processes_reason": "rustdesk (compute, 260 MiB)"},
                                                        comparable=False),
    "tt/op00_saxpy/naive/n1x/timing.json": base("tt", "op00_saxpy", "naive", "n1x", 0.5118240000000001, 0.612,
                                                timer="tt_device_profiler"),
    "vk/op00_saxpy/naive/n1x/timing.json": base("vk", "op00_saxpy", "naive", "n1x", 0.0177, 0.031, timer="vk_timestamp",
                                                measure=True, power_state=POWER, comparable=True,
                                                spec={"op00_saxpy_naive": {"0": 64}}),
    "fake/op01_relu_fwd/passthrough/relu1_b100/timing.json": {
        "backend": "fake", "op": "op01_relu_fwd", "variant": "passthrough", "case": "relu1_b100", "timer": "none",
        "warmup": 0, "iters_ms": [], "median_ms": None, "host_wall_ms": None},
}
COLUMNS = ("path\tbackend\top\tvariant\tcase\ttimer\twarmup\titers\tmedian_ms\thost_wall_ms\tmeasure\tcomparable\t"
           "mem_clock_mhz\tcore_clock_mhz\treason\tprocesses\tspec")
PROCESSES = ('{"before":[{"name":"Xorg","type":"graphics","used_memory_mib":167},{"name":"gnome-shell","type":'
             '"graphics","used_memory_mib":9}],"after":[{"name":"Xorg","type":"graphics","used_memory_mib":167},'
             '{"name":"gnome-shell","type":"graphics","used_memory_mib":9}]}')
# the expected row of each file, by its path
ROWS = {
    "again/cuda/op00_saxpy/naive/n1x/timing.json": "\t".join([
        "again/cuda/op00_saxpy/naive/n1x/timing.json", "cuda", "op00_saxpy", "naive", "n1x", "cudaEvent", "10", "2",
        "0.0152", "0.0199", "true", "false", "9501-9751", "1695-1695", "rustdesk (compute, 260 MiB)", PROCESSES, "-"]),
    "cuda/op00_saxpy/naive/n1x/timing.json": "\t".join([
        "cuda/op00_saxpy/naive/n1x/timing.json", "cuda", "op00_saxpy", "naive", "n1x", "cudaEvent", "10", "2",
        "0.014336000196635723", "0.018736000000000003", "true", "true", "9501-9751", "1695-1695", "-", PROCESSES,
        "-"]),
    "cuda/op00_saxpy/naive/n4x/timing.json": "\t".join([
        "cuda/op00_saxpy/naive/n4x/timing.json", "cuda", "op00_saxpy", "naive", "n4x", "cudaEvent", "10", "2",
        "0.063488", "0.0685", "false", "false", "null-null", "null-null", "the state was not observed: 3 of 3",
        '{"before":null,"after":null}', "-"]),
    "fake/op01_relu_fwd/passthrough/relu1_b100/timing.json": "\t".join([
        "fake/op01_relu_fwd/passthrough/relu1_b100/timing.json", "fake", "op01_relu_fwd", "passthrough", "relu1_b100",
        "none", "0", "0", "null", "null", "-", "-", "-", "-", "-", "-", "-"]),
    "tt/op00_saxpy/naive/n1x/timing.json": "\t".join([
        "tt/op00_saxpy/naive/n1x/timing.json", "tt", "op00_saxpy", "naive", "n1x", "tt_device_profiler", "10", "2",
        "0.5118240000000001", "0.612", "-", "-", "-", "-", "-", "-", "-"]),
    "vk/op00_saxpy/naive/n1x/timing.json": "\t".join([
        "vk/op00_saxpy/naive/n1x/timing.json", "vk", "op00_saxpy", "naive", "n1x", "vk_timestamp", "10", "2",
        "0.0177", "0.031", "true", "true", "9501-9751", "1695-1695", "-", PROCESSES, '{"op00_saxpy_naive":{"0":64}}']),
}


def write_runs(root, runs=RUNS):
    for path, timing in runs.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(json.dumps(timing) if not isinstance(timing, str) else timing)
    return root


def table(directory):
    return subprocess.run([sys.executable, str(SCRIPT), str(directory)], capture_output=True, text=True, timeout=60)


def data_rows(done):
    lines = [line for line in done.stdout.splitlines() if not line.startswith("#")]
    assert lines[0] == COLUMNS, lines[0]
    return lines[1:]


def test_each_file_is_one_row_as_its_file_records_it(tmp_path):
    done = table(write_runs(tmp_path / "runs"))
    assert done.returncode == 0 and done.stderr == "", done.stderr
    head = done.stdout.splitlines()[:3]
    assert head[0].endswith(": 6 timing.json file(s)") and head[0].startswith("# timing_table: "), head
    assert head[1:] == ["# each row is one run as its timing.json records it: no run is left out, no time is rounded "
                        "or averaged", "# backends are compared only by scripts/timer_check.py on large performance "
                                   "cases, each pair measured in both orders"]
    assert data_rows(done) == [ROWS[path] for path in sorted(ROWS)]


def test_an_absent_comparable_is_a_dash_and_never_false(tmp_path):
    """bk_tt's timing.json and a run that times nothing have no "measure" or "comparable": "-", not false."""
    rows = {row.split("\t")[0]: row.split("\t") for row in data_rows(table(write_runs(tmp_path / "runs")))}
    for path in ("tt/op00_saxpy/naive/n1x/timing.json", "fake/op01_relu_fwd/passthrough/relu1_b100/timing.json"):
        assert rows[path][10:12] == ["-", "-"], rows[path]


def test_a_run_that_is_not_comparable_keeps_its_row(tmp_path):
    rows = data_rows(table(write_runs(tmp_path / "runs")))
    assert ROWS["cuda/op00_saxpy/naive/n4x/timing.json"] in rows
    assert ROWS["again/cuda/op00_saxpy/naive/n1x/timing.json"] in rows


def test_the_times_are_the_recorded_numbers_unrounded(tmp_path):
    rows = {row.split("\t")[0]: row.split("\t") for row in data_rows(table(write_runs(tmp_path / "runs")))}
    assert rows["cuda/op00_saxpy/naive/n1x/timing.json"][8:10] == ["0.014336000196635723", "0.018736000000000003"]
    assert rows["tt/op00_saxpy/naive/n1x/timing.json"][8] == "0.5118240000000001"
    assert rows["fake/op01_relu_fwd/passthrough/relu1_b100/timing.json"][5:10] == ["none", "0", "0", "null", "null"]


def test_two_runs_of_one_case_are_two_rows_and_no_figure_compares_runs(tmp_path):
    """The two cuda op00_saxpy naive n1x runs (0.014336000196635723 and 0.0152 ms) stay two rows; the output has the
    three "#" lines, the column line and one line per file, and nothing else."""
    done = table(write_runs(tmp_path / "runs"))
    rows = [row.split("\t") for row in data_rows(done)]
    n1x = [row[8] for row in rows if row[1:5] == ["cuda", "op00_saxpy", "naive", "n1x"]]
    assert sorted(n1x) == ["0.014336000196635723", "0.0152"]
    assert len(done.stdout.splitlines()) == 3 + 1 + len(RUNS)
    table_part = "\n".join(line for line in done.stdout.splitlines() if not line.startswith("#")).lower()
    for word in ("mean", "average", "ratio", "pair", "sum"):
        assert word not in table_part, word


@pytest.mark.parametrize("text, why", [
    ("{not json", "unreadable: JSONDecodeError: "),
    ("[1, 2]", "unreadable: not a JSON object but list"),
    (json.dumps({key: value for key, value in RUNS["cuda/op00_saxpy/naive/n1x/timing.json"].items()
                 if key != "median_ms"}), "unreadable: no median_ms (CONTEXT §7)"),
], ids=["not-json", "not-an-object", "a-key-missing"])
def test_a_file_that_cannot_be_read_has_its_row_and_exit_1(tmp_path, text, why):
    done = table(write_runs(tmp_path / "runs", {**RUNS, "broken/timing.json": text}))
    assert done.returncode == 1 and "a timing.json could not be read" in done.stderr, done.stderr
    rows = data_rows(done)
    assert len(rows) == len(RUNS) + 1 and all(ROWS[path] in rows for path in ROWS)
    (broken,) = [row.split("\t") for row in rows if row.startswith("broken/")]
    assert broken[:14] == ["broken/timing.json", *["-"] * 13] and broken[14].startswith(why), broken
    assert broken[15:] == ["-", "-"]


def test_a_symbolic_link_is_not_followed(tmp_path):
    """A link to a directory is not descended; a timing.json that is a link has a row saying so (exit 1)."""
    runs = write_runs(tmp_path / "runs")
    (tmp_path / "elsewhere" / "x").mkdir(parents=True)
    (tmp_path / "elsewhere" / "x" / "timing.json").write_text(json.dumps(RUNS["tt/op00_saxpy/naive/n1x/timing.json"]))
    (runs / "linked-directory").symlink_to(tmp_path / "elsewhere")
    done = table(runs)
    assert done.returncode == 0 and len(data_rows(done)) == len(RUNS), done.stdout
    (runs / "linked.json").write_text("{}")
    (runs / "link").mkdir()
    (runs / "link" / "timing.json").symlink_to(runs / "linked.json")
    done = table(runs)
    assert done.returncode == 1
    (row,) = [row for row in data_rows(done) if row.startswith("link/")]
    assert "unreadable: a symbolic link, not followed" in row


def test_a_directory_that_is_not_one_exits_2(tmp_path):
    done = table(tmp_path / "nothing")
    assert done.returncode == 2 and "is not a directory" in done.stderr and done.stdout == ""
