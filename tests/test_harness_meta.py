"""The outcome table of the runner tests, one whole pytest session per row (tests/conftest.py's session and
outcome table; CONTEXT §1.5, §8).

tests/test_runner_case.py checks the judging of one run (Harness.check, called on throwaway runners); this module
checks what a session makes of it. Each row of the table (ROWS) starts pytest in a subprocess from the repository
root, as `uv run pytest` does, so with pyproject.toml's configuration (the options plugin loaded with
`-p tests.runner_options`, xfail_strict, empty_parameter_set_mark = fail_at_collect) and tests/conftest.py:

    pytest -p no:cacheprovider -v tests/test_runner_case.py -k "test_runner_case[" --backends=fake
        --fake-runner=<tmp>/runner.py --cases-dir=<cases> --out-dir=<tmp>/out --build-dir=<tmp>/no-build

- the runner: a throwaway script written for the row, whose `list` prints the row's lines and whose `run` is
  tests/test_runner_case.py's RUNNER followed by the row's body; so the fake backend lists whatever kinds the row
  needs, kernel and passthrough_bf16 included (tests/tolerances.py's key ("fake", "fp32", "det") judges a kernel);
- the cases (Row.cases): every session runs the dump check first (tests/conftest.py, step 0), as a real session
  does, and no row turns it off: there is no way to. So a row that runs tests runs them on dumped cases that pass
  the check: the session's own cases directory (the whole dump, read only), or a tree of its batch-100 cases
  only, hard links to its files; op02_softmax_ce's cases model_b100 and model_b128 (outputs loss (1,) and dx
  (100, 10), (128, 10)) are the ones the rows' runners list. The other kinds: a cases directory that does not
  exist (no check, no cases), and two that fail the check and stop the session. These rows need the whole dump
  in the session's cases directory (tests/case_files.dump_problems() empty), and fail without it;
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
tests/conftest.py), and tests/conftest.py sets BK_CASES_DIR in os.environ for its session. The subprocesses
inherit this process's environment, TMPDIR included, get no --basetemp and use no tmp_path, so their temporary
files, if any, stay under this session's temporary directory. Every session that runs on the whole dump spends
about 6 s on the dump check (the batch-100 tree about 3 s).

The CI workflow runs without a GPU: test_the_sessions_are_the_same_with_a_failing_nvidia_smi_first_on_path runs
every row's session again, with a stand-in nvidia-smi first on PATH that leaves a marker file and exits 127. Each
gives its row's outcome, and the marker file does not appear: no session starts nvidia-smi (the fake backend is
never device-checked, the row that requests cuda as well finds no bk_cuda, and the dump check needs no device).
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pytest

from tests import case_files
from tests.test_runner_case import (BF16, GOOD, KERNEL, OP, PASSTHROUGH, REPOSITORY, RUNNER, SPEC_CASES, STUB, ZEROS,
                                    pytest_session, write_spec_case)

SESSION = ("-v", "tests/test_runner_case.py", "-k", "test_runner_case[")
OK, FAILED, INTERRUPTED = pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.INTERRUPTED

SAXPY = "op00_saxpy passthrough passthrough fp32 det"  # a second op, without cases where the directory is missing
NO_CASES = "fake/op00_saxpy/passthrough/no-cases"
MISSING = "for a missing runner or missing cases"  # the count line of the summary section: "1 test stands ..."
NOTES = "dump check notes (ref.dump --check: information, not violations)"  # the summary section of the notes
STOPPED = "the session is stopped before any test reads the cases (CONTEXT §1.5)"  # the dump check's stop
CPU_ONLY = ("Without a GPU or the Tenstorrent card, run the CPU-only checks: `uv run pytest --backends=fake`")
B100, B128 = SPEC_CASES
LOOSE = f"{OP} loose kernel fp32 det"  # a kernel variant with an override (row variant-override)
ANOTHER_NUMPY = "0.0.0+another"  # the NumPy version in the batch-100 tree's environment.json


# The plugin of the row variant-override: two fabricated overrides under the fake runner's key, set before any
# test runs (tests/conftest.py reads tests/tolerances.py's OVERRIDES when it judges and when it writes the summary).
OVERRIDES_PLUGIN = """\
def pytest_configure(config):
    from tests import tolerances
    from tests.compare import Tol

    loose = tolerances.Override(Tol(ref="fp32", bound=tolerances.isclose(1e-4, 1e-5)),
                                "fabricated for this session: a correct but less accurate dx")
    tolerances.OVERRIDES = {("fake", "fp32", "det"): {("op02_softmax_ce", "loose", "dx"): loose,
                                                      ("op02_softmax_ce", "unlisted", "dx"): loose}}
"""


def at(variant, case=B100):
    """The id of a parameter of test_runner_case: the fake backend's op02_softmax_ce variant on case."""
    return f"fake/{OP}/{variant}/{case}"


def each(variant, outcome):
    """{id: outcome} of the variant on both cases."""
    return {at(variant, case): outcome for case in SPEC_CASES}


# The kinds of cases directory a row's session gets (Row.cases): the first three are the trees fixture's.
DUMPED = {
    "whole": "the session's own cases directory, the whole dump (read only)",
    "b100": "its cases of batch size 100 (and those without a batch size), none of 128, hard links to its files; "
            f"environment.json records NumPy {ANOTHER_NUMPY}: a note of the dump check, not a violation",
    "corrupted": "the b100 tree, its environment.json the session's, with one value of op02_softmax_ce/model_b100/"
                 "dx.f32.npy 1 % off: an fp32-bound violation",
}
WRITTEN = {
    "none": "a directory that does not exist: no dump check, and no cases",
    "tiny": "op02_softmax_ce's two cases written by write_spec_case (values chosen here, no environment.json, no "
            "other case): violations of the dump check",
}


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
    cases: str = "whole"  # the cases directory: a key of DUMPED or WRITTEN
    runner: bool = True  # False: no runner file at --fake-runner
    collection_errors: int = 0
    prelude: str = ""  # the runner's `run` starts with this, before RUNNER (and its numpy import)
    plugin: str = ""  # a plugin module the session loads (-p bk_row_plugin), when not empty


ROWS = {
    # Runner file missing: fails; the summary counts it. No op is listed, so no case is read.
    "missing-runner": Row(
        (), "", {"fake/no-runner": "failed"}, FAILED, runner=False, cases="none",
        says=("runner.py is missing (--fake-runner names it",
              f"1 test stands {MISSING}: 0 skipped (--allow-missing-backend), 1 failed")),
    # Cases of a listed op missing: the dump of batch size 100 alone passes the dump check (it is complete for the
    # batch sizes it has), so model_b128 is missing and fails, and model_b100 runs. The tree's environment.json
    # names another NumPy: the dump check's note is in its summary section, and nothing fails on it.
    "missing-cases": Row(
        (PASSTHROUGH,), GOOD, {at("passthrough", B100): "passed", at("passthrough", B128): "failed"}, FAILED,
        cases="b100",
        says=(f"1 test stands {MISSING}: 0 skipped (--allow-missing-backend), 1 failed", NOTES,
              f'numpy: "{ANOTHER_NUMPY}" in the tree'),
        failures={at("passthrough", B128): (f"{OP}/model_b128: missing (a case of ref/case_spec.py",)},
        matches=(r"^ref\.dump --check \S+: no violation, \d+ case directories checked in \d+\.\d s; 1 note in the "
                 r"summary$",)),
    # No cases directory: no dump check, and every listed op is one no-cases parameter, failing.
    "no-cases-directory": Row(
        (SAXPY, PASSTHROUGH), GOOD, {NO_CASES: "failed", f"fake/{OP}/passthrough/no-cases": "failed"}, FAILED,
        cases="none",
        says=("no cases of op00_saxpy in", f"no cases of {OP} in",
              f"2 tests stand {MISSING}: 0 skipped (--allow-missing-backend), 2 failed"),
        matches=(r"^ref\.dump --check \S+: not run, the cases directory is missing \(the tests that read the cases "
                 r"fail on that\)$",)),
    # --allow-missing-backend: a missing runner (cuda) and a missing case are skips, counted in the summary; the
    # missing hardware runner points to the CPU-only command, in its reason and in the summary section.
    "allow-missing-backend": Row(
        (PASSTHROUGH,), GOOD,
        {at("passthrough", B100): "passed", at("passthrough", B128): "skipped", "cuda/no-runner": "skipped"},
        OK, backends="fake,cuda", options=("--allow-missing-backend",), cases="b100",
        says=(f"2 tests stand {MISSING}: 2 skipped (--allow-missing-backend), 0 failed",
              "SKIPPED test_runner_case[cuda/no-runner]", f"SKIPPED test_runner_case[{at('passthrough', B128)}]",
              "for the CPU-only checks, without a GPU or the Tenstorrent card: `uv run pytest --backends=fake`",
              CPU_ONLY)),
    # No parameter at all (no backend requested; a runner that lists nothing is a list-error): a collection error.
    "no-parameters": Row(
        (), "", {}, INTERRUPTED, collection_errors=1, backends="", cases="none",
        says=("Empty parameter set in 'test_runner_case'", "Interrupted: 1 error during collection")),
    # Cases that fail the dump check (written here: no environment.json, and every case of the spec but these two
    # missing): the session stops before collection, exit 2, no test runs; the first DUMP_CHECK_SHOWN violations
    # are printed, then how many more and the command that prints them all.
    "dump-check-violations": Row(
        (PASSTHROUGH,), GOOD, {}, INTERRUPTED, cases="tiny",
        says=(STOPPED, "    environment.json [environment]: missing", "no tests ran"),
        matches=(r"ref\.dump --check \S+: \d+ violations, 2 case directories checked in \d+\.\d s; ",
                 r"^    \.\.\. \d+ more; `uv run python -m ref\.dump --check \S+` prints them all")),
    # One expected value of dumped cases changed: the same stop, with that value's violation.
    "dump-check-corrupted-value": Row(
        (PASSTHROUGH,), GOOD, {}, INTERRUPTED, cases="corrupted",
        says=(STOPPED, f"    {OP}/model_b100 [fp32-bound] dx.f32.npy: 1 of 1000 elements are farther from fp64 than "
                       "the bound", "no tests ran"),
        matches=(r"ref\.dump --check \S+: 1 violation, \d+ case directories checked in \d+\.\d s; ",
                 r"^    `uv run python -m ref\.dump --check \S+` prints them all")),
    # Exit 2 with the sentinel as the last line of stderr: xfail, for a stub and for a kernel.
    "exit-2-with-sentinel": Row(
        (KERNEL, STUB), "print('compiling', file=sys.stderr)\nprint(SENTINEL, file=sys.stderr)\nsys.exit(2)",
        {**each("naive", "xfailed"), **each("stub", "xfailed")}, OK,
        matches=(r"^ref\.dump --check \S+: no violation, \d+ case directories checked in \d+\.\d s$",)),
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
    # load of the CI-condition test (all rows at once), well below the sleep.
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
    # zeros, each condition of the zeros kind (tests/conftest.py's outcome table) broken by a variant of kind zeros,
    # on both cases. Only `zeros` keeps every condition; zeros_bf16 has no tolerance key, zeros_flat writes dx flat,
    # zeros_one a 1 in dx, zeros_f64 writes float64. Each reason is asserted in the failure section of its
    # parameter. (A case whose output zeros pass, so that it cannot catch a kernel that writes zeros, fails the
    # dump check if its output is all zero; one of tiny values is tests/test_runner_case.py's, on one run.)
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
        {**each("zeros", "passed"),
         **{at(variant, case): "failed" for variant in ("zeros_bf16", "zeros_f64", "zeros_flat", "zeros_one")
            for case in SPEC_CASES}},
        FAILED,
        failures={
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
    # A variant's tolerance override (tests/tolerances.py, OVERRIDES), fabricated by the session's plugin: with
    # the same outputs (dx 1e-6 off), the kernel loose is judged under its override of dx and passes, naive under
    # the table's entry and fails. The summary section lists both overrides, with the variant that uses each, and
    # says that no candidate test evaluated them.
    "variant-override": Row(
        (KERNEL, LOOSE), "write_outputs(lambda name, array: array + np.float32(1e-6) if name == 'dx' else array)\n"
                         "write_timing()",
        {**each("loose", "passed"), **each("naive", "failed")}, FAILED, plugin=OVERRIDES_PLUGIN,
        says=("tolerance overrides (tests/tolerances.py, OVERRIDES: in force in this session)",
              f"(fake, fp32, det) {OP} variant loose, output dx: isclose(rtol=0.0001, atol=1e-05) against fp32 in "
              "place of isclose(rtol=5e-07, atol=1.6e-09) against fp32",
              "    reason: fabricated for this session: a correct but less accurate dx",
              f"    listed: used: the fake runner lists {OP} loose, a kernel under this key",
              f"(fake, fp32, det) {OP} variant unlisted, output dx: ", "    listed: not used by any listed variant\n",
              "    admits: not evaluated in this session (no candidate test ran)"),
        failures={at("naive", case): ("dx: compare() under Tol(ref='fp32', bound=isclose(rtol=5e-07, atol=1.6e-09)): "
                                      "reason 'tolerance'",) for case in SPEC_CASES}),
    # passthrough_bf16 (outputs rounded to bfloat16): passes, its error in the summary.
    "passthrough-bf16-report": Row(
        (BF16,), "write_outputs(lambda name, array: to_bf16(array))\nwrite_timing()",
        each("passthrough_bf16", "passed"), OK,
        says=("passthrough_bf16 error (against the fp32 expected output; reported, not judged)",),
        matches=(rf"^{re.escape(at('passthrough_bf16'))} +loss +\S+ +\S+ +[01]/1$",
                 rf"^{re.escape(at('passthrough_bf16'))} +dx +\S+ +\S+ +[1-9][0-9]*/1000$")),
}


def _link_or_copy(source, target):
    """A hard link to source at target, or a copy where the file system cannot link them."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def link_cases(source, target, keep):
    """target: every case directory source/<op>/<case>/ whose case name keep(name) accepts, as a directory of its
    own with hard links to its files. Hard links and not symbolic links, which the dump check refuses. Nothing
    is ever written to a file of target in place: a file to change is replaced (unlinked, then written)."""
    for op_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        for case_dir in sorted(op_dir.iterdir()):
            if keep(case_dir.name):
                shutil.copytree(case_dir, target / op_dir.name / case_dir.name, copy_function=_link_or_copy)


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """{kind: cases directory} for the kinds of DUMPED, built once from the session's cases directory, which must
    be the whole dump (it passed the dump check when this session started)."""
    whole = case_files.cases_dir().resolve()
    problems = case_files.dump_problems()
    if problems:
        pytest.fail(f"the rows on dumped cases need the whole dump in {whole}: " + "; ".join(problems[:5])
                    + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""), pytrace=False)
    batch_100 = lambda name: not name.endswith(f"_b{case_files.DUMP_BATCHES[1]}")  # noqa: E731
    environment = json.loads((whole / "environment.json").read_text(encoding="ascii"))
    b100, corrupted = tmp_path_factory.mktemp("b100"), tmp_path_factory.mktemp("corrupted")
    link_cases(whole, b100, batch_100)
    (b100 / "environment.json").write_text(json.dumps({**environment, "numpy": ANOTHER_NUMPY}), encoding="ascii")
    link_cases(whole, corrupted, batch_100)
    shutil.copy2(whole / "environment.json", corrupted / "environment.json")
    dx = corrupted / OP / B100 / "dx.f32.npy"
    values = np.load(dx)
    values.flat[0] *= np.float32(1.01)
    dx.unlink()  # a new file: the hard link to the session's dx.f32.npy is dropped, that file is not written
    np.save(dx, values, allow_pickle=False)
    return {"whole": whole, "b100": b100, "corrupted": corrupted}


def runner_script(listed, body, prelude=""):
    """A throwaway runner: `list` prints listed; `run` is prelude, then RUNNER followed by body."""
    listing = "".join(f"{line}\n" for line in listed)
    return (f"import sys\n\nif sys.argv[1:] == ['list']:\n    sys.stdout.write({listing!r})\n    sys.exit(0)\n\n"
            + textwrap.dedent(prelude) + "\n" + RUNNER + textwrap.dedent(body) + "\n")


def cases_dir(row, directory, trees):
    """The --cases-dir of row's session (Row.cases): one of trees, or written into directory."""
    if row.cases in DUMPED:
        return trees[row.cases]
    cases = directory / "cases"
    if row.cases == "tiny":
        for name in SPEC_CASES:
            write_spec_case(cases, name, 0.3)
    return cases


def session(row, directory, trees, env=()):
    """Run row's session with its runner and outputs in directory (created here) and its cases (cases_dir), env
    added to the environment; the completed process."""
    directory.mkdir(parents=True, exist_ok=True)
    cases = cases_dir(row, directory, trees)
    runner = directory / "runner.py"
    if row.runner:
        runner.write_text(runner_script(row.listed, row.body, row.prelude))
    plugin = ()
    if row.plugin:
        (directory / "bk_row_plugin.py").write_text(row.plugin)
        plugin, env = ("-p", "bk_row_plugin"), {**dict(env), "PYTHONPATH": str(directory)}
    return pytest_session(*SESSION, f"--backends={row.backends}", f"--fake-runner={runner}", f"--cases-dir={cases}",
                          f"--out-dir={directory / 'out'}", f"--build-dir={directory / 'no-build'}", *row.options,
                          *plugin, env=env)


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
def test_outcome_table_row(name, tmp_path, request):
    """The session of one row of the outcome table gives the row's outcome."""
    row = ROWS[name]
    check(row, session(row, tmp_path, request.getfixturevalue("trees") if row.cases in DUMPED else {}))


NVIDIA_SMI = '''\
#!/bin/sh
echo "nvidia-smi $*" >> {marker}
exit 127
'''


def test_the_sessions_are_the_same_with_a_failing_nvidia_smi_first_on_path(tmp_path, trees):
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
        sessions = {name: pool.submit(session, row, tmp_path / name, trees, env) for name, row in ROWS.items()}
    differ = {}
    for name, done in sessions.items():
        try:
            check(ROWS[name], done.result())
        except AssertionError as error:
            differ[name] = str(error)
    assert not differ, "\n\n".join(f"--- row {name}:\n{error}" for name, error in differ.items())
    assert not marker.exists(), marker.read_text()
