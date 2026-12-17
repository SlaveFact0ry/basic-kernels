"""The outcome table of the runner tests, one whole pytest session per row (blueprint "pytest Discovery and
Outcomes", its table, and "Registry and Variant Kinds"; CONTEXT §1.5, §8; task 024).

tests/test_runner_case.py checks the judging of one run (Harness.check, called on throwaway runners); this module
checks what a session makes of it. Each row of the table (ROWS) starts pytest in a subprocess from the repository
root, as `uv run pytest` does, so with pyproject.toml's configuration (the options plugin loaded with
`-p tests.runner_options`, xfail_strict, empty_parameter_set_mark = fail_at_collect) and tests/conftest.py:

    pytest -p no:cacheprovider -v tests/test_runner_case.py -k "test_runner_case[" --backends=fake
        --fake-runner=<tmp>/runner.py --cases-dir=<tmp>/cases --out-dir=<tmp>/out --build-dir=<tmp>/no-build

- the runner: a throwaway script written for the row, whose `list` prints the row's lines and whose `run` is
  tests/test_runner_case.py's RUNNER followed by the row's body; so the fake backend lists whatever kinds the row
  needs, kernel and passthrough_bf16 included (tests/tolerances.py's key ("fake", "fp32", "det") judges a kernel);
- the cases: op02_softmax_ce's two cases of the case spec, model_b100 and model_b128 (outputs loss (1,) and dx
  (100, 10), (128, 10)), written by tests/test_runner_case.write_spec_case with the spec's names and shapes and
  the row's dx scale, so that tests/case_files.dump_problems() finds them as the spec has them;
  op02_softmax_ce is the only op with cases, so a listed op00_saxpy has none (its no-cases parameter). Only
  test_runner_case runs, which checks the cases of the ops the runner lists against the spec and no others, so
  the directory need not be the whole dump (the modules that read every case assert the whole of
  dump_problems());
- --build-dir names a directory that does not exist, so that a row requesting cuda finds no bk_cuda;
- `-k "test_runner_case["` selects the parameters of test_runner_case and no other test of the module, and keeps
  the session's own exit code when collection fails (a node id that cannot be collected makes it 4).

Each session is compared with its row: the outcome of every parameter (the -v lines), the counts of the last line
(passed, failed, skipped, xfailed, errors; warnings and deselected left out), the exit code, and text the output
holds: each failure's reason and the tail of stderr, so that a parameter cannot fail for another reason, and the
summary sections; where a row names the parameter a text belongs to (failures), the text must be in that
parameter's own failure section. Where a row fails a run, the run is wrong in that one way only (otherwise the
runner does what a run of its kind that passes, or a stub that is an xfail, does), so that a harness that missed
it would report another outcome or, at least, another reason.

Subprocesses and not pytester's in-process runs: the session must be the repository's own (its configuration and
tests/conftest.py), and tests/conftest.py sets BK_CASES_DIR in os.environ for its session.

The CI condition of task 024 is test_the_sessions_are_the_same_with_a_failing_nvidia_smi_first_on_path: every row's
session again, with a stand-in nvidia-smi first on PATH that leaves a marker file and exits 127. Each gives its
row's outcome, and the marker file does not appear: no session starts nvidia-smi (the fake backend is never
device-checked, and the row that requests cuda as well finds no bk_cuda).
"""

import os
import re
import shlex
import subprocess
import sys
import textwrap
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pytest

from tests.test_runner_case import (BF16, GOOD, KERNEL, OP, PASSTHROUGH, REPOSITORY, RUNNER, SPEC_CASES, STUB, ZEROS,
                                    pytest_session, write_spec_case)

SESSION = ("-v", "tests/test_runner_case.py", "-k", "test_runner_case[")
OK, FAILED, INTERRUPTED = pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.INTERRUPTED

SAXPY = "op00_saxpy passthrough passthrough fp32 det"  # an op without a case in the session's cases directory
NO_CASES = "fake/op00_saxpy/passthrough/no-cases"
MISSING = "for a missing runner or missing cases"  # the count line of the summary section: "1 test stands ..."
B100, B128 = SPEC_CASES


def at(variant, case=B100):
    """The id of a parameter of test_runner_case: the fake backend's op02_softmax_ce variant on case."""
    return f"fake/{OP}/{variant}/{case}"


def each(variant, outcome):
    """{id: outcome} of the variant on both cases."""
    return {at(variant, case): outcome for case in SPEC_CASES}


@dataclass(frozen=True)
class Row:
    """A row of the outcome table and the session that shows it."""

    listed: tuple[str, ...]  # the runner's `list`, one "op variant kind precision determinism" per line
    body: str  # the runner's `run` after RUNNER, which defines variant, case, out, SENTINEL, write_outputs, ...
    outcomes: dict[str, str]  # parameter id -> passed, failed, skipped or xfailed
    exit: int  # the session's exit code
    says: tuple[str, ...] = ()  # text in the session's output
    failures: dict[str, tuple[str, ...]] = field(default_factory=dict)  # id -> text in that id's failure section
    matches: tuple[str, ...] = ()  # regular expressions, each matching a line of the session's output
    backends: str = "fake"
    options: tuple[str, ...] = ()
    cases: dict[str, float] = field(default_factory=lambda: {B100: 0.3, B128: 0.3})  # case -> dx scale
    runner: bool = True  # False: no runner file at --fake-runner
    collection_errors: int = 0
    prelude: str = ""  # the runner's `run` starts with this, before RUNNER (and its numpy import)


ROWS = {
    # Runner file missing: fails; the summary counts it.
    "missing-runner": Row(
        (), "", {"fake/no-runner": "failed"}, FAILED, runner=False,
        says=("runner.py is missing (--fake-runner names it",
              f"1 test stands {MISSING}: 0 skipped (--allow-missing-backend), 1 failed")),
    # No cases of a listed op: fails; the op with a case runs.
    "missing-cases": Row(
        (SAXPY, PASSTHROUGH), GOOD, {NO_CASES: "failed", **each("passthrough", "passed")}, FAILED,
        says=("no cases of op00_saxpy in", f"1 test stands {MISSING}: 0 skipped (--allow-missing-backend), 1 failed")),
    # --allow-missing-backend: a missing runner (cuda) and an op without cases are skips, counted in the summary.
    "allow-missing-backend": Row(
        (SAXPY, PASSTHROUGH), GOOD, {NO_CASES: "skipped", **each("passthrough", "passed"), "cuda/no-runner": "skipped"},
        OK, backends="fake,cuda", options=("--allow-missing-backend",),
        says=(f"2 tests stand {MISSING}: 2 skipped (--allow-missing-backend), 0 failed",
              "SKIPPED test_runner_case[cuda/no-runner]", f"SKIPPED test_runner_case[{NO_CASES}]")),
    # No parameter at all (no backend requested; a runner that lists nothing is a list-error): a collection error.
    "no-parameters": Row(
        (), "", {}, INTERRUPTED, collection_errors=1, backends="",
        says=("Empty parameter set in 'test_runner_case'", "Interrupted: 1 error during collection")),
    # Exit 2 with the sentinel as the last line of stderr: xfail, for a stub and for a kernel.
    "exit-2-with-sentinel": Row(
        (KERNEL, STUB), "print('compiling', file=sys.stderr)\nprint(SENTINEL, file=sys.stderr)\nsys.exit(2)",
        {**each("naive", "xfailed"), **each("stub", "xfailed")}, OK),
    # Exit 2 without the sentinel: fails.
    "exit-2-without-sentinel": Row(
        (STUB,), "print('usage: run <op> --variant <v>', file=sys.stderr)\nsys.exit(2)", each("stub", "failed"),
        FAILED, says=(f"exit 2 without the sentinel 'BK_NOT_IMPLEMENTED op={OP} variant=stub' as the last line",
                      "exited 2", "    usage: run <op> --variant <v>")),
    # Exit 1 after every output and timing.json: fails.
    "exit-1": Row(
        (PASSTHROUGH,), f"{GOOD}\nprint('bk_fake: error: device lost', file=sys.stderr)\nsys.exit(1)",
        each("passthrough", "failed"), FAILED,
        says=("the run failed (timing.json was written)", "exited 1", "    bk_fake: error: device lost")),
    # Another exit code (3) and the death by a signal, after every output and timing.json: fail.
    "other-exit-code": Row(
        (PASSTHROUGH, ZEROS), '''
            write_outputs(lambda name, array: np.zeros_like(array) if variant == "zeros" else array)
            write_timing()
            print("bk_fake: ending", file=sys.stderr, flush=True)
            if variant == "passthrough":
                sys.exit(3)
            os.kill(os.getpid(), signal.SIGKILL)
        ''', {**each("passthrough", "failed"), **each("zeros", "failed")}, FAILED,
        says=("exited 3", "killed by signal SIGKILL", "    bk_fake: ending")),
    # Longer than --runner-timeout (a runner that would then write every output and timing.json): fails.
    # The marker is printed before RUNNER's numpy import, and the timeout leaves seconds for the start under the
    # load of the CI-condition test (16 sessions at once), well below the sleep.
    "timeout": Row(
        (PASSTHROUGH,), f"import time\ntime.sleep(60)\n{GOOD}", each("passthrough", "failed"), FAILED,
        options=("--runner-timeout=3",), prelude="print('hanging', file=sys.stderr, flush=True)",
        says=("the run took longer than --runner-timeout 3 s", "timed out after", "    hanging")),
    # Exit 0 of kind stub, with every output and timing.json: fails.
    "stub-exit-0": Row(
        (STUB,), GOOD, each("stub", "failed"), FAILED, says=("exit 0 from kind stub",)),
    # passthrough one ulp off in one element of dx: fails.
    "passthrough-not-bitwise": Row(
        (PASSTHROUGH,), "write_outputs(lambda name, array: ulp_up(array) if name == 'dx' else array)\nwrite_timing()",
        each("passthrough", "failed"), FAILED,
        says=("dx: not the fp32 expected output bit for bit: reason 'bitwise': 1 of 1000 elements over",)),
    # zeros, each condition of the Registry table broken by a variant of kind zeros, on two cases: model_b100, and
    # model_b128 whose dx is 0 (signed zeros), so that zeros pass dx's comparison under any bound. Only `zeros` on
    # model_b100 keeps every condition; zeros_bf16 has no tolerance key, zeros_flat writes dx flat, zeros_one a 1 in
    # dx, zeros_f64 writes float64. Each reason is asserted in the failure section of its parameter.
    "zeros-violation": Row(
        (ZEROS, f"{OP} zeros_bf16 zeros bf16 det", f"{OP} zeros_f64 zeros fp32 det", f"{OP} zeros_flat zeros fp32 det",
         f"{OP} zeros_one zeros fp32 det"),
        '''
            def zeros(name, array):
                if variant == "zeros_flat":
                    return np.zeros(array.size, np.float32)
                if variant == "zeros_f64":
                    return np.zeros(array.shape, np.float64)
                result = np.zeros_like(array)
                if variant == "zeros_one" and name == "dx":
                    result.flat[0] = 1
                return result


            write_outputs(zeros)
            write_timing()
        ''',
        {**{at(variant, case): "failed" for variant in ("zeros", "zeros_bf16", "zeros_f64", "zeros_flat", "zeros_one")
            for case in SPEC_CASES}, at("zeros"): "passed"},
        FAILED, cases={B100: 0.3, B128: 0.0},
        failures={
            at("zeros", B128): ("dx: compare() must fail the zeros output as 'tolerance' under the runner's own key",
                                "(this case cannot catch a kernel that writes zeros)"),
            **{at("zeros_bf16", case): ("loss: no tolerance for the zeros check: tests/tolerances.py: no PROVISIONAL "
                                        "key ('fake', 'bf16', 'det')", "dx: no tolerance for the zeros check")
               for case in SPEC_CASES},
            at("zeros_f64", B100): ("loss: float64 (1,), not float32 (1,)",
                                    "dx: float64 (100, 10), not float32 (100, 10)"),
            at("zeros_f64", B128): ("loss: float64 (1,), not float32 (1,)",
                                    "dx: float64 (128, 10), not float32 (128, 10)"),
            at("zeros_flat", B100): ("dx: float32 (1000,), not float32 (100, 10)",),
            at("zeros_flat", B128): ("dx: float32 (1280,), not float32 (128, 10)",),
            at("zeros_one", B100): ("dx: 1 of 1000 elements are not 0",),
            at("zeros_one", B128): ("dx: 1 of 1280 elements are not 0",)}),
    # A kernel whose outputs are 1 off fails its comparison; one that writes the expected outputs passes.
    "kernel-comparison-failure": Row(
        (f"{OP} exact kernel fp32 det", f"{OP} plus_one kernel fp32 det"),
        "write_outputs(lambda name, array: array + np.float32(1) if variant == 'plus_one' else array)\nwrite_timing()",
        {**each("exact", "passed"), **each("plus_one", "failed")}, FAILED,
        says=("loss: compare() under Tol(", "dx: compare() under Tol(", "reason 'tolerance'")),
    # A kernel without a tolerance key (fp32 nondet) fails; the same outputs under fp32 det pass.
    "missing-tolerance-key": Row(
        (f"{OP} atomic kernel fp32 nondet", KERNEL), GOOD, {**each("atomic", "failed"), **each("naive", "passed")},
        FAILED,
        says=("no tolerance: tests/tolerances.py: no PROVISIONAL key ('fake', 'fp32', 'nondet')",)),
    # timing.json without host_wall_ms: fails.
    "timing-json-schema": Row(
        (PASSTHROUGH,), "write_outputs()\nwrite_timing(drop=['host_wall_ms'])", each("passthrough", "failed"), FAILED,
        says=("timing.json keys must be exactly backend, op, variant, case, timer, warmup, iters_ms, median_ms, "
              "host_wall_ms: missing 'host_wall_ms'",)),
    # passthrough_bf16 (outputs rounded to bfloat16): passes, its error in the summary (loss 1.25 is exact in bf16).
    "passthrough-bf16-report": Row(
        (BF16,), "write_outputs(lambda name, array: to_bf16(array))\nwrite_timing()",
        each("passthrough_bf16", "passed"), OK,
        says=("passthrough_bf16 error (against the fp32 expected output; reported, not judged)",),
        matches=(rf"^{re.escape(at('passthrough_bf16'))} +loss +0 +0 +0/1$",
                 rf"^{re.escape(at('passthrough_bf16'))} +dx +\S+ +\S+ +[1-9][0-9]*/1000$")),
}


def runner_script(listed, body, prelude=""):
    """A throwaway runner: `list` prints listed; `run` is prelude, then RUNNER followed by body."""
    listing = "".join(f"{line}\n" for line in listed)
    return (f"import sys\n\nif sys.argv[1:] == ['list']:\n    sys.stdout.write({listing!r})\n    sys.exit(0)\n\n"
            + textwrap.dedent(prelude) + "\n" + RUNNER + textwrap.dedent(body) + "\n")


def session(row, directory, env=()):
    """Run row's session with its runner, cases and outputs in directory (created here), env added to the
    environment; the completed process."""
    cases = directory / "cases"
    for name, dx_scale in row.cases.items():
        write_spec_case(cases, name, dx_scale)
    runner = directory / "runner.py"
    if row.runner:
        runner.write_text(runner_script(row.listed, row.body, row.prelude))
    return pytest_session(*SESSION, f"--backends={row.backends}", f"--fake-runner={runner}", f"--cases-dir={cases}",
                          f"--out-dir={directory / 'out'}", f"--build-dir={directory / 'no-build'}", *row.options,
                          env=env)


VERBOSE_LINE = re.compile(r"^tests/test_runner_case\.py::test_runner_case\[(?P<id>[^\]]+)\] "
                          r"(?P<outcome>PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)\b", re.MULTILINE)
OUTCOMES = {"PASSED": "passed", "FAILED": "failed", "SKIPPED": "skipped", "XFAIL": "xfailed", "XPASS": "xpassed",
            "ERROR": "errors"}
LAST_LINE = re.compile(r"=+ (?P<counts>.+) in \d+\.\d+s(?: \(\d+:\d\d:\d\d\))? =+")
NOUNS = {"error": "errors", "warning": "warnings"}  # pytest writes "1 error", "2 errors"
NOT_COUNTED = ("warnings", "deselected")


def outcomes(stdout):
    """{parameter id: outcome} from the -v lines."""
    return {match["id"]: OUTCOMES[match["outcome"]] for match in VERBOSE_LINE.finditer(stdout)}


def counts(stdout):
    """{outcome: count} from the last line ("=== 1 failed, 2 passed in 0.50s ==="), without NOT_COUNTED."""
    lines = stdout.rstrip().splitlines()
    match = LAST_LINE.fullmatch(lines[-1]) if lines else None
    assert match, f"no summary line at the end of the output: {lines[-1:]}"
    found = {NOUNS.get(noun, noun): int(count) for count, noun in re.findall(r"(\d+) (\w+)", match["counts"])}
    return {noun: count for noun, count in found.items() if noun not in NOT_COUNTED}


FAILURE_HEADER = re.compile(r"^_+ test_runner_case\[(?P<id>[^\]]+)\] _+$", re.MULTILINE)
BANNER = re.compile(r"^=+ .* =+$", re.MULTILINE)


def failure_sections(stdout):
    """{parameter id: its section of FAILURES}: from its header line to the next header or banner."""
    headers = list(FAILURE_HEADER.finditer(stdout))
    sections = {}
    for header, following in zip(headers, headers[1:] + [None]):
        text = stdout[header.end():following.start() if following else len(stdout)]
        banner = BANNER.search(text)
        sections[header["id"]] = text[:banner.start()] if banner else text
    return sections


def check(row, done):
    """Assert that the session done shows row."""
    output = done.stdout + done.stderr
    assert outcomes(done.stdout) == row.outcomes, output
    wanted = Counter(row.outcomes.values())
    if row.collection_errors:
        wanted["errors"] += row.collection_errors
    assert counts(done.stdout) == dict(wanted), output
    assert done.returncode == row.exit, output
    absent = [text for text in row.says if text not in output]
    assert not absent, output
    sections = failure_sections(done.stdout)
    misplaced = {id: [text for text in texts if text not in sections.get(id, "")] for id, texts in row.failures.items()}
    assert not any(misplaced.values()), (misplaced, output)
    unmatched = [pattern for pattern in row.matches if not re.search(pattern, output, re.MULTILINE)]
    assert not unmatched, output


@pytest.mark.parametrize("name", ROWS)
def test_outcome_table_row(name, tmp_path):
    """The session of one row of the outcome table gives the row's outcome."""
    check(ROWS[name], session(ROWS[name], tmp_path))


NVIDIA_SMI = '''\
#!/bin/sh
echo "nvidia-smi $*" >> {marker}
exit 127
'''


def test_the_sessions_are_the_same_with_a_failing_nvidia_smi_first_on_path(tmp_path):
    """The CI condition: with a stand-in nvidia-smi first on PATH that leaves a marker file and exits 127, every
    row's session gives the row's outcome and the marker file does not appear. The stand-in is shown to be the
    nvidia-smi the device check starts (it leaves the marker) before the sessions run, concurrently."""
    marker = tmp_path / "nvidia-smi-was-started"
    stand_in = tmp_path / "path" / "nvidia-smi"
    stand_in.parent.mkdir()
    stand_in.write_text(NVIDIA_SMI.format(marker=shlex.quote(str(marker))))
    stand_in.chmod(0o755)
    env = {"PATH": f"{stand_in.parent}{os.pathsep}{os.environ.get('PATH', '')}"}

    check_run = subprocess.run([sys.executable, str(REPOSITORY / "scripts" / "device_check.py"), "cuda"],
                               capture_output=True, text=True, env={**os.environ, **env}, timeout=120)
    assert check_run.returncode == 1 and "exit 127" in check_run.stdout + check_run.stderr, check_run
    assert marker.read_text().startswith("nvidia-smi --query-gpu=name")
    marker.unlink()

    with ThreadPoolExecutor(max_workers=min(len(ROWS), os.cpu_count() or 1)) as pool:
        sessions = {name: pool.submit(session, row, tmp_path / name, env) for name, row in ROWS.items()}
    differ = {}
    for name, done in sessions.items():
        try:
            check(ROWS[name], done.result())
        except AssertionError as error:
            differ[name] = str(error)
    assert not differ, "\n\n".join(f"--- row {name}:\n{error}" for name, error in differ.items())
    assert not marker.exists(), marker.read_text()
