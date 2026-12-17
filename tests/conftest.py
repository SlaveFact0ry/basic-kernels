"""Discovery, parametrisation and outcomes of the runner tests (blueprint "pytest Discovery and Outcomes",
"Registry and Variant Kinds", "Runtime Isolation and Device Use"; CONTEXT §1.5, §1.7, §7, §8).

Options (`uv run pytest --help`, group "basic-kernels"; defined in tests/runner_options.py, a plugin that
pyproject.toml loads with -p, so that `--build-dir DIR` works with DIR an existing path):

    --backends               cuda,vk,tt   runners to run, comma-separated: cuda, vk, tt, fake (CI: fake)
    --build-dir              BK_BUILD_DIR every C++ runner is <build-dir>/bin/bk_<backend>; without it, each is
                                          build/<preset>/bin/bk_<backend> (cuda: cuda, vk: vulkan, tt: tt)
    --cases-dir              cases        the cases (tests/case_files.py; below)
    --out-dir                out          the runs' outputs, <out-dir>/<backend>/<op>/<variant>/<case>/; a
                                          usage error if it is, lies in or contains the cases directory
    --warmup, --iters        10, 100      passed to the runners as they are
    --allow-missing-backend  off          a missing runner or missing cases are a skip, not a failure
    --runner-timeout         600          seconds; a run that takes longer is ended and fails
    --fake-runner            tests/fake_runner.py   the fake backend's runner, a Python script run with this
                                          interpreter (the harness's own tests give it a throwaway runner)

A path option works as `--opt PATH` and as `--opt=PATH`, with one exception (tests/runner_options.py): an existing
path outside the repository written as `--opt PATH` with no test path in the repository on the command line (or
with --rootdir); pytest then finds no configuration and stops with "unrecognized arguments". `--opt=PATH` always
works.

The cases directory: there is one, tests/case_files.cases_dir(), which every test of the session reads.
--cases-dir, when given, sets BK_CASES_DIR to its absolute path for the session (restored at the end), so that
case_files.cases_dir() returns it; without it, --cases-dir is what case_files.cases_dir() returns ($BK_CASES_DIR,
else cases/ at the repository root). Relative paths given as options are relative to the directory pytest is
started in; the defaults are relative to the repository root.

The session:

1. Discovery, once per session, when a test that needs the runners is collected (test_runner_case: its
   parameters) or set up (tests/test_registry.py, fixture runner_lists); never for a session without them, such
   as `uv run pytest tests/test_dump.py`. Each requested backend's runner file is looked for. Then, before any
   runner is started, scripts/device_check.py checks the hardware backends (cuda, vk, tt) whose runner is there,
   once, read only (CONTEXT §1.7); a backend whose runner is missing starts nothing and is not checked, and fake
   is never checked. If a device is busy or the check cannot run, the session stops (exit 2, interrupted) with
   the check's output, and no runner is started. Then each runner's `list` is called. The results (Discovery) are
   kept on the config; the session fixture runner_lists hands the same results to tests/test_registry.py. (The
   blueprint's device check at session start, moved to just before the runners start.)
2. Parameters of test_runner_case (fixture runner_case), id backend/op/variant/case: one per listed (op,
   variant) and case of the op, the case directories checked against the case spec first: the cases of
   ref/case_spec.py at tests/case_files.DUMP_BATCHES, by tests/case_files.dump_problems(), for every op a requested
   runner lists (the ops no runner lists are not this test's; the modules that read every case assert the whole
   list). A problem replaces the parameter it concerns, under the same id:
   - backend/op/variant/<case> of a case of the spec without its directory: missing (fails; a skip with
     --allow-missing-backend, counted in the summary section "missing runners and cases");
   - backend/op/variant/<entry> of a case directory whose manifest differs from the spec, which lacks a file its
     manifest names or holds one it does not name, and of an entry that is not a case of the spec: fails always;
   - backend/op/variant/no-cases when none of the op's cases has a directory (also when the cases directory is
     missing or empty): one per (op, variant), missing as above, and no line per missing case;
   - cases/<entry> for a problem of no op (an entry at the top that is not an op): fails always.
   Besides: backend/no-runner for a missing runner (missing as above), backend/list-error for a runner whose
   `list` failed, printed no line, printed more than LIST_OUTPUT_LIMIT bytes or a line that is not "op variant
   kind precision determinism" (fails always). No parameter at all (no backend requested) is a collection error
   (empty_parameter_set_mark = fail_at_collect, pyproject.toml). test_registry's tests take one parameter per
   requested backend (fixture registry_backend).
3. Each parameter runs its runner once (Harness.check): the output directory is emptied first, then
   `<runner> run <op> --variant <v> --case <case dir> --out <out dir> --warmup <w> --iters <i>`, and the
   outcome follows the table below.

Outcomes (Harness.check; "fails" attaches the command, the exit code and the last lines of stderr). A runner's
stdout and stderr are read as they come and only their last OUTPUT_TAIL_BYTES are kept (Tail), however much it
prints; the last line of stderr is the true last line (the sentinel), or none if it is longer than that.

- timeout (--runner-timeout): fails. The runner starts in a session of its own, so its process group holds it
  and its children only; on timeout that group gets SIGTERM, then SIGKILL after KILL_GRACE_S. Nothing else is
  signalled and no device is reset. When the runner itself had ended and only a process left in its group held
  its output open, the failure says so ("the runner exited N but a process in its group still holds its
  output").
- exit 2 with `BK_NOT_IMPLEMENTED op=<op> variant=<v>` (this run's op and variant) as the last line of stderr
  (Q11): xfail for the kinds stub and kernel. A skeleton kind (passthrough, passthrough_bf16, zeros) is the
  harness's own and exit 2 fails it; so does a timing.json left by an exit 2.
- exit 2 without that sentinel as the last stderr line, exit 1, any other exit code, death by a signal: fails.
- exit 0 of kind stub: fails.
- exit 0 otherwise: the output directory holds exactly <name>.npy for every expected output of the manifest and
  timing.json (backend tt may also leave the directory tt_profiler, blueprint "Runtime Isolation"); timing.json
  meets the schema (timing_problems) and is not older than any output; then by kind:
  - passthrough: every output equals the fp32 expected output bit for bit (compare with EXACT);
  - zeros: every output is float32 of the manifest shape and all zero, and compare() fails it as "tolerance"
    under the runner's own key (lookup with the list's precision and determinism, per output; BatchNorm's
    entries judge against the fp64 file) and as "bitwise" under EXACT; a missing key fails;
  - passthrough_bf16: every output float32 of the manifest shape and finite; its error against the fp32 file is
    reported in the summary section "passthrough_bf16 error", not judged;
  - kernel: compare() passes under lookup(backend, precision, determinism, op, output) for every output; a
    missing key fails.

The case manifest is read before the run and must have exactly CONTEXT §6's eight keys (a missing or any other
key fails the parameter), name the op and the case directory, and have expected-output entries of exactly the
keys fp64, fp32, shape.

Known limits (questions for the owner, not changed here): collecting tests/test_runner_case.py starts the device
check and each present runner's `list`, which its parameters need, even when -k or --collect-only selects no
test that runs on a device; a child of a runner that leaves the process group with setsid survives a timeout; a
runner that writes outside its output directory is not detected; a session in which --allow-missing-backend
skips every runner test exits 0; xfail_strict = true does not reach the runner tests, whose xfails are
pytest.xfail() calls, not markers; with a hardware backend whose runner lists only some ops, a problem in a case
of an op no runner lists is not reported by tests/test_runner_case.py but by the whole-dump assertions of
tests/test_harness_negative.py and tests/test_tolerances.py, so running the runner-case file alone can miss it; a
runner that exits but leaves a child in its process group holding its stdout or stderr is read until
--runner-timeout before it fails (the wait is the whole timeout); the tests that need a directory outside the
repository tree (tests/test_runner_case.py, fixture outside) are skipped, with the reason shown, when neither
pytest's base temp nor the system temp lies outside every pytest project (a pytest configuration file in it or
above it: this repository's, or that of a project the repository or its copy sits in).
tests/case_files.dump_problems() compares the cases with the spec by names, interface (inputs, outputs, params)
and the files present; it does not read the arrays (values, finiteness, all-zero outputs, the
in-place rules, the fp32 bounds), their .npy headers, environment.json or the other manifest values (seed,
ref_commit, layout). `uv run python -m ref.dump --check <cases>` checks those, and the pytest session does not
run it.

Open for the C++ runners (S4-S6): that timing.json is written after every output cannot be seen from outside
the process: two writes in a row share one st_mtime_ns on this file system in most trials. The harness checks
what it can observe (timing.json exists only after exit 0, and its mtime is not older than any output's); the
strict order is tested for the fake runner in tests/test_fake_runner.py (an audit hook logs the writes) and has
no test yet for bk_cuda, bk_vk and bk_tt.
"""

import dataclasses
import json
import math
import os
import re
import selectors
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from ref.case_spec import BACKENDS as HARDWARE_BACKENDS
from tests import case_files
from tests.compare import compare
from tests.tolerances import EXACT, lookup

REPOSITORY = Path(__file__).resolve().parents[1]
DEVICE_CHECK = REPOSITORY / "scripts" / "device_check.py"
OPTIONS_PLUGIN = "tests.runner_options"  # the options; pyproject.toml: addopts = "... -p tests.runner_options"
FAKE_RUNNER = REPOSITORY / "tests" / "fake_runner.py"

FAKE = "fake"
BACKENDS = (*HARDWARE_BACKENDS, FAKE)  # cuda, vk, tt: the C++ runners
PRESETS = {"cuda": "cuda", "vk": "vulkan", "tt": "tt"}  # CMakePresets.json: build/<preset>/bin/bk_<backend>
BUILD_DIR_VARIABLE = "BK_BUILD_DIR"

KINDS = ("stub", "passthrough", "passthrough_bf16", "zeros", "kernel")
NOT_IMPLEMENTABLE_KINDS = ("stub", "kernel")  # the kinds whose exit 2 with the sentinel is an xfail; the others
# (passthrough, passthrough_bf16, zeros) the skeleton registers and implements for every op
DETERMINISMS = ("det", "nondet")
NAME = re.compile(r"[A-Za-z0-9_]+")  # op, variant, precision and case names; also the run's directory names
SENTINEL = "BK_NOT_IMPLEMENTED op={op} variant={variant}"  # Q11

MANIFEST_KEYS = ("op", "case", "seed", "ref_commit", "layout", "inputs", "expected", "params")  # CONTEXT §6
EXPECTED_KEYS = ("fp64", "fp32", "shape")
TIMING_FILE = "timing.json"
TIMING_KEYS = ("backend", "op", "variant", "case", "timer", "warmup", "iters_ms", "median_ms", "host_wall_ms")
DEVICE_TIMERS = {"cuda": "cudaEvent", "vk": "vk_timestamp", "tt": "tt_device_profiler"}  # Q10 (b)
SPEC_BACKENDS = ("vk",)  # timing.json has "spec" for bk_vk only (Q10 (b))
OUTPUT_DIRECTORIES = {"tt": ("tt_profiler",)}  # TT_METAL_PROFILER_DIR=<out_dir>/tt_profiler (blueprint)
# median_ms against the median of iters_ms: both are printed by the runner, so they may differ in the last digit
# printed. 1e-6 ms is 1 ns, below the CUDA event resolution (about 0.5 us).
MEDIAN_TOLERANCE_MS = 1e-6

KILL_GRACE_S = 5.0  # after SIGTERM to a timed-out runner's group, the time before SIGKILL
OUTPUT_TAIL_BYTES = 64 * 1024  # kept of a run's stdout and of its stderr: the failure message and the sentinel
LIST_OUTPUT_LIMIT = 1024 * 1024  # a `list` that prints more on stdout is a list-error
READ_CHUNK = 64 * 1024
DEVICE_CHECK_TIMEOUT_S = 300  # device_check.py runs up to three nvidia-smi queries of at most 30 s each
STDERR_TAIL_LINES = 20


# ---------------------------------------------------------------------------------------------------
# Options.


@dataclass(frozen=True)
class Options:
    backends: tuple[str, ...]
    build_dir: Path | None
    cases_dir: Path
    out_dir: Path
    warmup: int
    iters: int
    allow_missing: bool
    timeout: float
    fake_runner: Path


OPTIONS = pytest.StashKey[Options]()
RECORD = pytest.StashKey["Record"]()
DISCOVERY = pytest.StashKey[dict]()
DEVICE_STOP = pytest.StashKey[str]()  # why the device check stopped the session
SAVED_CASES_DIR = pytest.StashKey[tuple]()


def _path(config, value):
    """An option's path, relative to the directory pytest was started in."""
    return (config.invocation_params.dir / value).resolve()


def _options(config):
    if not config.pluginmanager.hasplugin(OPTIONS_PLUGIN):
        raise pytest.UsageError(f"the runner options are not loaded: pyproject.toml's addopts loads them with "
                                f"`-p {OPTIONS_PLUGIN}` (is pyproject.toml the configuration of this session?)")
    backends = tuple(dict.fromkeys(name.strip() for name in config.getoption("backends").split(",")
                                   if name.strip()))
    unknown = [name for name in backends if name not in BACKENDS]
    if unknown:
        raise pytest.UsageError(f"--backends: unknown {', '.join(unknown)} (known: {', '.join(BACKENDS)})")
    build_dir = config.getoption("build_dir")
    if build_dir is not None:
        build_dir = _path(config, build_dir)
    elif os.environ.get(BUILD_DIR_VARIABLE):
        build_dir = Path(os.environ[BUILD_DIR_VARIABLE]).resolve()
    cases_dir = config.getoption("cases_dir")
    cases_dir = _path(config, cases_dir) if cases_dir is not None else case_files.cases_dir().resolve()
    out_dir = config.getoption("out_dir")
    out_dir = _path(config, out_dir) if out_dir is not None else REPOSITORY / "out"
    fake_runner = config.getoption("fake_runner")
    fake_runner = _path(config, fake_runner) if fake_runner is not None else FAKE_RUNNER
    warmup, iters, timeout = (config.getoption(name) for name in ("warmup", "iters", "runner_timeout"))
    if warmup < 0:
        raise pytest.UsageError(f"--warmup must be at least 0, got {warmup}")
    if iters < 1:
        raise pytest.UsageError(f"--iters must be at least 1, got {iters}")
    if not (math.isfinite(timeout) and timeout > 0):
        raise pytest.UsageError(f"--runner-timeout must be a positive number of seconds, got {timeout}")
    out, cases = out_dir.resolve(), cases_dir.resolve()
    if out == cases or cases in out.parents or out in cases.parents:
        raise pytest.UsageError(f"--out-dir {out} and the cases directory {cases} overlap: the runs' outputs must "
                                f"neither be, lie in nor contain the cases")
    return Options(backends, build_dir, cases_dir, out_dir, warmup, iters,
                   config.getoption("allow_missing_backend"), timeout, fake_runner)


def pytest_configure(config):
    options = _options(config)
    config.stash[OPTIONS] = options
    config.stash[RECORD] = Record()
    if config.getoption("cases_dir") is not None:
        variable = case_files.CASES_DIR_VARIABLE
        config.stash[SAVED_CASES_DIR] = (os.environ.get(variable),)
        os.environ[variable] = str(options.cases_dir)


def pytest_unconfigure(config):
    saved = config.stash.get(SAVED_CASES_DIR, None)
    if saved is not None:
        variable, (value,) = case_files.CASES_DIR_VARIABLE, saved
        if value is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = value


# ---------------------------------------------------------------------------------------------------
# Running a process: the device check, a runner's list and run.


class Tail:
    """The last `limit` bytes read from a stream, and how many bytes and lines were read: a run's output is read as
    it comes and only this much is kept, whatever the runner prints (memory bounded)."""

    def __init__(self, limit):
        self.limit = limit
        self.kept = bytearray()
        self.bytes = 0
        self.newlines = 0
        self.ends_with_newline = True

    def add(self, chunk):
        self.bytes += len(chunk)
        self.newlines += chunk.count(b"\n")
        self.ends_with_newline = chunk.endswith(b"\n")
        self.kept += chunk
        del self.kept[:max(0, len(self.kept) - self.limit)]

    @property
    def lines(self):
        return self.newlines + (0 if self.ends_with_newline else 1)

    def text(self):
        """The kept bytes as text, from the first line kept whole: when earlier bytes were dropped, the line they cut
        into is dropped too, so that the last line of the text is the stream's true last line, or there is none
        (a last line longer than the limit)."""
        kept = bytes(self.kept)
        if self.bytes > len(kept):
            kept = kept[kept.find(b"\n") + 1:] if b"\n" in kept else b""
        return kept.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Completed:
    """A finished process: stdout and stderr are the last bytes of each (Tail.text)."""

    command: tuple[str, ...]
    returncode: int | None  # None: timed out
    stdout: str
    stderr: str
    seconds: float
    stdout_bytes: int = 0
    stderr_lines: int = 0
    note: str | None = None
    exited: int | None = None  # timed out: the runner's own exit code if it had ended and a child held its output

    @property
    def timed_out(self):
        return self.returncode is None

    def describe(self):
        """The command, how it ended, and the last STDERR_TAIL_LINES lines of stderr."""
        if self.timed_out and self.exited is not None:
            ended = (f"exited {self.exited}, but a process in its group still held its output after {self.seconds:.1f} "
                     f"s; the group was ended (SIGTERM, then SIGKILL)")
        elif self.timed_out:
            ended = f"timed out after {self.seconds:.1f} s; its process group was ended (SIGTERM, then SIGKILL)"
        elif self.returncode < 0:
            ended = f"killed by signal {signal.Signals(-self.returncode).name}"
        else:
            ended = f"exited {self.returncode}"
        tail = self.stderr.splitlines()[-STDERR_TAIL_LINES:]
        heading = f"stderr, last {len(tail)} of {self.stderr_lines} lines:" if self.stderr_lines else "stderr: empty"
        lines = [f"`{shlex.join(self.command)}` {ended}", heading, *(f"    {line}" for line in tail)]
        return "\n".join(lines + ([self.note] if self.note else []))


class _Output:
    """A running process's stdout and stderr, read as they come into a Tail each."""

    def __init__(self, process, stdout_limit, stderr_limit):
        self.stdout, self.stderr, self.note = Tail(stdout_limit), Tail(stderr_limit), None
        self.selector = selectors.DefaultSelector()
        self.selector.register(process.stdout, selectors.EVENT_READ, self.stdout)
        self.selector.register(process.stderr, selectors.EVENT_READ, self.stderr)

    def read(self, deadline):
        """Read until both streams end (True) or until the time.monotonic() deadline (False)."""
        while self.selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            for key, _ in self.selector.select(remaining):
                chunk = os.read(key.fd, READ_CHUNK)
                if chunk:
                    key.data.add(chunk)
                else:
                    self.selector.unregister(key.fileobj)
        return True


def _signal_group(process, signum):
    """Send signum to the process group the runner leads: start_new_session made its id the runner's pid, which
    stays reserved while any member lives, so the signal reaches the runner and its children and nothing else."""
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass  # the whole group has exited


def _end_group(process, grace, output):
    """SIGTERM to the group, SIGKILL after grace seconds (also to children that outlived the runner), then read
    what is left of the output for at most grace seconds."""
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process, signal.SIGKILL)
    process.wait()
    if not output.read(time.monotonic() + grace):
        output.note = "(output not read to the end: a process that left the runner's process group holds it)"


def run_process(command, timeout, grace=KILL_GRACE_S, stdout_limit=OUTPUT_TAIL_BYTES, stderr_limit=OUTPUT_TAIL_BYTES):
    """Run command in a new session (its own process group), stdin from /dev/null, its stdout and stderr read as
    they come and only their last stdout_limit and stderr_limit bytes kept; end the group on timeout. OSError if
    it cannot be started."""
    command = tuple(str(part) for part in command)
    started = time.monotonic()
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    output = _Output(process, stdout_limit, stderr_limit)
    finished, exited = False, None
    try:
        deadline = started + timeout
        if output.read(deadline):
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
                finished = True
            except subprocess.TimeoutExpired:  # it closed its output and kept running
                pass
        if not finished:
            exited = process.poll()  # not None: the runner has ended, a process left in its group holds the output
            _end_group(process, grace, output)
    except BaseException:  # interrupted (Ctrl-C): leave no runner behind
        _end_group(process, grace, output)
        raise
    finally:
        output.selector.close()
        process.stdout.close()
        process.stderr.close()
    return Completed(command, process.returncode if finished else None, output.stdout.text(), output.stderr.text(),
                     time.monotonic() - started, output.stdout.bytes, output.stderr.lines, output.note, exited)


# ---------------------------------------------------------------------------------------------------
# Discovery: each runner and its list.


@dataclass(frozen=True)
class ListRow:
    op: str
    variant: str
    kind: str
    precision: str
    determinism: str


def parse_list(text):
    """The rows of a runner's `list` output, one "op variant kind precision determinism" per line (Q10 (a));
    ValueError naming the first line that is not."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split(" ")
        if len(fields) != 5:
            raise ValueError(f"line {number} {line!r}: not five fields 'op variant kind precision determinism' "
                             "separated by single spaces")
        op, variant, kind, precision, determinism = fields
        names = [name for name in (op, variant, precision) if not NAME.fullmatch(name)]
        if names:
            raise ValueError(f"line {number} {line!r}: {names[0]!r} is not letters, digits and _")
        if kind not in KINDS:
            raise ValueError(f"line {number} {line!r}: kind {kind!r} is not one of {', '.join(KINDS)}")
        if determinism not in DETERMINISMS:
            raise ValueError(f"line {number} {line!r}: determinism {determinism!r} is not one of "
                             f"{', '.join(DETERMINISMS)}")
        rows.append(ListRow(*fields))
    return tuple(rows)


@dataclass(frozen=True)
class Discovery:
    """A backend's runner and its `list`: rows, or the problem that left none (missing: the runner file is not
    there)."""

    backend: str
    runner: Path
    command: tuple[str, ...] | None = None
    list_run: Completed | None = None
    rows: tuple[ListRow, ...] = ()
    problem: str | None = None
    missing: bool = False


def runner_path(backend, options):
    if backend == FAKE:
        return options.fake_runner
    if options.build_dir is not None:
        return options.build_dir / "bin" / f"bk_{backend}"
    return REPOSITORY / "build" / PRESETS[backend] / "bin" / f"bk_{backend}"


def device_check(config, backends):
    """scripts/device_check.py for backends, the hardware backends whose runner is there, before any runner starts
    (CONTEXT §1.7). If a device is busy or cannot be read, or the check does not run, the session stops (pytest.exit,
    exit 2) with the reason; the reason is kept on the config, so that the session stops again, without another
    check, if anything asks for the runners after that."""
    stopped = config.stash.get(DEVICE_STOP, None)
    if stopped is not None:
        pytest.exit(stopped, returncode=pytest.ExitCode.INTERRUPTED)
    shown = f"scripts/device_check.py {' '.join(backends)}"
    try:
        done = subprocess.run([sys.executable, str(DEVICE_CHECK), *backends], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=DEVICE_CHECK_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        stopped = f"{shown} could not run ({error}); the session is stopped, no runner was started (CONTEXT §1.7)"
    else:
        output = (done.stdout + done.stderr).rstrip()
        if done.returncode != 0:
            stopped = (f"{shown}: exit {done.returncode}, not every device is available; the session is stopped, no "
                       f"runner was started (CONTEXT §1.7)\n{output}")
    if stopped is not None:
        config.stash[DEVICE_STOP] = stopped
        pytest.exit(stopped, returncode=pytest.ExitCode.INTERRUPTED)
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"{shown}: exit 0")
        for line in output.splitlines():
            reporter.write_line(f"    {line}")


def _discover(backend, path, options):
    if not path.is_file():
        if backend == FAKE:
            how = "--fake-runner names it"
        else:
            how = (f"build it with `cmake --preset {PRESETS[backend]} && cmake --build --preset {PRESETS[backend]}`, "
                   f"or give --build-dir or ${BUILD_DIR_VARIABLE}")
        return Discovery(backend, path, problem=f"runner {path} is missing ({how}; --allow-missing-backend makes "
                                                f"this a skip, CONTEXT §1.5)", missing=True)
    command = (sys.executable, str(path)) if backend == FAKE else (str(path),)
    try:
        list_run = run_process([*command, "list"], options.timeout, stdout_limit=LIST_OUTPUT_LIMIT)
    except OSError as error:
        return Discovery(backend, path, command, problem=f"runner {path} cannot be started: {error}")
    if list_run.returncode != 0:
        return Discovery(backend, path, command, list_run, problem=f"`list` failed: {list_run.describe()}")
    if list_run.stdout_bytes > LIST_OUTPUT_LIMIT:
        too_long = f"printed {list_run.stdout_bytes} bytes, more than {LIST_OUTPUT_LIMIT}"
        return Discovery(backend, path, command, list_run, problem=f"`list` of {path} {too_long}")
    try:
        rows = parse_list(list_run.stdout)
    except ValueError as error:
        return Discovery(backend, path, command, list_run, problem=f"`list` of {path}: {error}")
    if not rows:
        return Discovery(backend, path, command, list_run, problem=f"`list` of {path} printed no (op, variant)")
    return Discovery(backend, path, command, list_run, rows)


def discover(config):
    """{backend: Discovery} for the requested backends, once per session: the runner files, then the device check
    of the hardware backends whose runner is there, then each runner's `list`."""
    found = config.stash.get(DISCOVERY, None)
    if found is None:
        options = config.stash[OPTIONS]
        paths = {backend: runner_path(backend, options) for backend in options.backends}
        hardware = [backend for backend, path in paths.items()  # a runner file that can be started
                    if backend in HARDWARE_BACKENDS and path.is_file() and os.access(path, os.X_OK)]
        if hardware:
            device_check(config, hardware)
        found = config.stash[DISCOVERY] = {backend: _discover(backend, path, options)
                                           for backend, path in paths.items()}
    return found


def pytest_collection_modifyitems(config):
    """A device check that stopped the session while test_runner_case was collected (runner_cases): end the session
    here, after collection and before any test runs, with the check's reason."""
    stopped = config.stash.get(DEVICE_STOP, None)
    if stopped is not None:
        pytest.exit(stopped, returncode=pytest.ExitCode.INTERRUPTED)


@pytest.fixture(scope="session")
def runner_lists(request):
    """{backend: Discovery}: the runners and their `list`, once per session (at the collection of test_runner_case,
    which needs them for its parameters, or here); tests/test_registry.py reads them."""
    return discover(request.config)


# ---------------------------------------------------------------------------------------------------
# Parameters.


@dataclass(frozen=True)
class RunnerCase:
    """One parameter of test_runner_case: a listed (op, variant) of a backend on one case directory, or, with
    problem set, what stands in its place (missing: a missing runner, an op without cases or a missing case)."""

    id: str
    backend: str
    command: tuple[str, ...] | None = None
    row: ListRow | None = None
    case_dir: Path | None = None
    problem: str | None = None
    missing: bool = False


def _case_problems(root):
    """tests/case_files.dump_problems() for the cases directory root, each problem attributed by the path it starts
    with: ({(op, entry under the op): [problem]}, [problems of no op's entry]). Nothing when root is not a directory
    (then every op has no cases). If dump_problems() itself fails, that is one problem of no op's entry."""
    by_entry, others = {}, []
    if not root.is_dir():
        return by_entry, others
    try:
        problems = case_files.dump_problems()
    except Exception as error:  # a manifest it cannot read: the parameters still check each case they run
        return by_entry, [f"{root}: tests/case_files.dump_problems() failed: {type(error).__name__}: {error}"]
    for problem in problems:
        path, separator, _ = problem.partition(": ")
        try:
            parts = Path(path).relative_to(root).parts if separator else ()
        except ValueError:
            parts = ()
        if len(parts) >= 2:
            by_entry.setdefault(parts[:2], []).append(problem)
        else:
            others.append(problem)
    return by_entry, others


SKIP_HINT = "--allow-missing-backend makes this a skip, CONTEXT §1.5"


def _op_params(backend, command, row, root, spec_names, by_entry):
    """The parameters of one listed (op, variant) of backend (module docstring, step 2)."""
    prefix, op_dir = f"{backend}/{row.op}/{row.variant}", root / row.op
    entries = sorted(path.name for path in op_dir.iterdir()) if op_dir.is_dir() else []
    present = {name for name in entries if (op_dir / name).is_dir()}
    params = []
    if spec_names is None:  # an op the spec does not have (a dump problem of no op's entry): run what is there
        candidates = sorted(present)
    elif present & spec_names:
        candidates = sorted(set(entries) | spec_names)
    else:  # none of the op's cases: one no-cases parameter, not one per missing case; other entries still count
        candidates = [name for name in entries if (row.op, name) in by_entry or name not in spec_names]
    if not (present & (spec_names if spec_names is not None else present)):
        params.append(RunnerCase(f"{prefix}/no-cases", backend, command, row, missing=True,
                                 problem=f"no cases of {row.op} in {root} (<op>/<case>/manifest.json; "
                                         f"`{case_files.DUMP_COMMAND}`, or --cases-dir; {SKIP_HINT})"))
    for name in candidates:
        path, problems = op_dir / name, by_entry.get((row.op, name), [])
        if spec_names is not None and name in spec_names and not path.exists():
            problem = "\n".join(problems) or f"{path}: missing (a case of ref/case_spec.py)"
            params.append(RunnerCase(f"{prefix}/{name}", backend, command, row, missing=True,
                                     problem=f"{problem}\n({SKIP_HINT})"))
        elif problems:
            params.append(RunnerCase(f"{prefix}/{name}", backend, command, row, path, "\n".join(problems)))
        elif path.is_dir() and NAME.fullmatch(name) and (spec_names is None or name in spec_names):
            params.append(RunnerCase(f"{prefix}/{name}", backend, command, row, path))
        else:
            params.append(RunnerCase(f"{prefix}/{name}", backend, command, row, path,
                                     f"{path}: not a case directory of {row.op} in ref/case_spec.py"))
    return params


def runner_cases(config):
    """The parameters of test_runner_case (module docstring, step 2)."""
    try:
        discovered = discover(config)
    except pytest.exit.Exception:  # the device check stopped the session: pytest_collection_modifyitems ends it
        return [RunnerCase("device-check-stopped-the-session", "", problem=config.stash[DEVICE_STOP])]
    root = case_files.cases_dir()
    spec = {}
    for op, name in case_files.spec_cases():
        spec.setdefault(op, set()).add(name)
    by_entry, others = _case_problems(root)
    params = [RunnerCase(f"cases/{Path(problem.partition(': ')[0]).name or index}", "", problem=problem)
              for index, problem in enumerate(others)]
    for backend, found in discovered.items():
        if found.problem is not None:
            name = "no-runner" if found.missing else "list-error"
            params.append(RunnerCase(f"{backend}/{name}", backend, problem=found.problem, missing=found.missing))
            continue
        for row in found.rows:
            params += _op_params(backend, found.command, row, root, spec.get(row.op), by_entry)
    return params


def pytest_generate_tests(metafunc):
    if "runner_case" in metafunc.fixturenames:
        params = runner_cases(metafunc.config)
        metafunc.parametrize("runner_case", params, ids=[param.id for param in params])
    if "registry_backend" in metafunc.fixturenames:
        backends = list(metafunc.config.stash[OPTIONS].backends)
        metafunc.parametrize("registry_backend", backends, ids=backends)


# ---------------------------------------------------------------------------------------------------
# Checks of a run's files.


def manifest_problems(manifest, op, case):
    """The ways a case manifest breaks what the harness relies on: CONTEXT §6's eight keys and no other (decided
    2026-12-17), op and case those of its directories, expected-output entries of the keys fp64, fp32, shape."""
    if not isinstance(manifest, dict):
        return [f"a JSON {type(manifest).__name__}, not an object"]
    missing = [key for key in MANIFEST_KEYS if key not in manifest]
    unknown = [key for key in manifest if key not in MANIFEST_KEYS]
    if missing or unknown:
        return ["keys must be exactly CONTEXT §6's eight: " + ", ".join(
            [f"missing key {key!r}" for key in missing] + [f"unknown key {key!r}" for key in unknown])]
    problems = []
    if manifest["op"] != op:
        problems.append(f'"op" is {manifest["op"]!r}, the directory {op!r}')
    if manifest["case"] != case:
        problems.append(f'"case" is {manifest["case"]!r}, the directory {case!r}')
    expected = manifest["expected"]
    if not (isinstance(expected, dict) and expected):
        return problems + ['"expected" is not a non-empty object']
    for name, entry in expected.items():
        if not NAME.fullmatch(name):
            problems.append(f"expected output {name!r} is not letters, digits and _")
        elif not (isinstance(entry, dict) and sorted(entry) == sorted(EXPECTED_KEYS)):
            problems.append(f"expected output {name!r} has keys "
                            f"{sorted(entry) if isinstance(entry, dict) else entry!r}, not {list(EXPECTED_KEYS)}")
    return problems


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _reject_constant(name):
    raise ValueError(f"{name} is not JSON")


def timing_problems(text, rc, case, warmup, iters):
    """The ways timing.json breaks CONTEXT §7's keys and the blueprint's "timing.json Contract" (Q10 (b))."""
    try:
        timing = json.loads(text, parse_constant=_reject_constant)
    except ValueError as error:
        return [f"timing.json is not JSON: {error}"]
    if not isinstance(timing, dict):
        return [f"timing.json is a JSON {type(timing).__name__}, not an object"]
    keys = TIMING_KEYS + (("spec",) if rc.backend in SPEC_BACKENDS else ())
    missing = [key for key in keys if key not in timing]
    unknown = [key for key in timing if key not in keys]
    if missing or unknown:
        return [f"timing.json keys must be exactly {', '.join(keys)}: " + ", ".join(
            [f"missing {key!r}" for key in missing] + [f"unknown {key!r}" for key in unknown])]
    problems = []
    for key, want in (("backend", rc.backend), ("op", rc.row.op), ("variant", rc.row.variant), ("case", case)):
        if timing[key] != want:
            problems.append(f'timing.json "{key}" is {timing[key]!r}, not {want!r}')
    if not (_is_number(timing["warmup"]) and isinstance(timing["warmup"], int) and timing["warmup"] == warmup):
        problems.append(f'timing.json "warmup" is {timing["warmup"]!r}, not the --warmup given, {warmup}')
    timer = timing["timer"]
    want = DEVICE_TIMERS.get(rc.backend, "none") if rc.row.kind == "kernel" else "none"
    if timer != want:
        problems.append(f'timing.json "timer" is {timer!r}: a {rc.row.kind} run of {rc.backend} writes {want!r}')
    elif timer == "none":
        for key, value in (("iters_ms", []), ("median_ms", None), ("host_wall_ms", None)):
            if timing[key] != value:
                problems.append(f'timing.json "{key}" is {timing[key]!r}; with timer "none" it is '
                                f'{json.dumps(value)}')
    else:
        times = timing["iters_ms"]
        if not (isinstance(times, list) and len(times) == iters and all(_is_number(t) and t >= 0 for t in times)):
            problems.append(f'timing.json "iters_ms" is not a list of {iters} (--iters) finite numbers >= 0')
        elif not (_is_number(timing["median_ms"])
                  and abs(timing["median_ms"] - statistics.median(times)) <= MEDIAN_TOLERANCE_MS):
            problems.append(f'timing.json "median_ms" is {timing["median_ms"]!r}, the median of "iters_ms" is '
                            f"{statistics.median(times)!r}")
        if not (_is_number(timing["host_wall_ms"]) and timing["host_wall_ms"] >= 0):
            problems.append(f'timing.json "host_wall_ms" is {timing["host_wall_ms"]!r}, not a finite number >= 0')
    if rc.backend in SPEC_BACKENDS and not isinstance(timing["spec"], dict):
        problems.append(f'timing.json "spec" is {timing["spec"]!r}, not an object')
    return problems


def _result(result):
    """A CompareResult in one line."""
    if result.worst_index == ():
        return f"reason {result.reason!r} ({result.n_total} elements)"
    return (f"reason {result.reason!r}: {result.n_over} of {result.n_total} elements over, max_abs "
            f"{result.max_abs:.3g}, max_rel {result.max_rel:.3g}, worst at {result.worst_index}: actual "
            f"{result.worst_actual!r}, expected {result.worst_expected!r}")


# ---------------------------------------------------------------------------------------------------
# The harness: one run, judged.


@dataclass
class Record:
    """What the summary reports: the parameters that stand for something missing (id, reason, skipped), and the
    error of every passthrough_bf16 output (id, output, CompareResult against the fp32 file)."""

    missing: list = field(default_factory=list)
    bf16: list = field(default_factory=list)


@dataclass(frozen=True)
class Harness:
    out_dir: Path
    warmup: int
    iters: int
    timeout: float
    allow_missing: bool
    record: Record
    kill_grace: float = KILL_GRACE_S

    def isolated(self, out_dir, **changes):
        """A copy with its own out_dir and an empty Record (for the harness's own tests)."""
        return dataclasses.replace(self, out_dir=Path(out_dir), record=Record(), **changes)

    def runner_case(self, backend, command, line, case_dir):
        """A RunnerCase of backend's runner command, listed as line, on case_dir (for the harness's own tests)."""
        (row,) = parse_list(line)
        case_dir = Path(case_dir)
        return RunnerCase(f"{backend}/{row.op}/{row.variant}/{case_dir.name}", backend, tuple(command), row,
                          case_dir)

    def stand_in(self, id, problem, missing):
        """A missing runner or op without cases: fail, or skip with --allow-missing-backend (counted in the summary);
        any other problem: fail."""
        if missing:
            self.record.missing.append((id, problem, self.allow_missing))
            if self.allow_missing:
                pytest.skip(problem)
        pytest.fail(problem, pytrace=False)

    def check(self, rc):
        """Run rc once and judge the run by the outcome table (module docstring)."""
        if rc.problem is not None:
            self.stand_in(f"test_runner_case[{rc.id}]", rc.problem, rc.missing)
        case = self._case(rc)
        out = self.out_dir / rc.backend / rc.row.op / rc.row.variant / case.name
        self._empty(out, case.path)
        command = [*rc.command, "run", rc.row.op, "--variant", rc.row.variant, "--case", case.path, "--out", out,
                   "--warmup", self.warmup, "--iters", self.iters]
        try:
            done = run_process(command, self.timeout, self.kill_grace)
        except OSError as error:
            pytest.fail(f"cannot start `{shlex.join(map(str, command))}`: {error}", pytrace=False)
        self._judge(rc, case, out, done)

    def _case(self, rc):
        case = case_files.DumpedCase(rc.row.op, rc.case_dir.name, rc.case_dir)
        where = rc.case_dir / "manifest.json"
        try:
            manifest = case.manifest
        except (OSError, ValueError) as error:
            pytest.fail(f"{where}: cannot be read: {error}", pytrace=False)
        problems = manifest_problems(manifest, rc.row.op, rc.case_dir.name)
        if problems:
            pytest.fail("\n".join(f"{where}: {problem}" for problem in problems), pytrace=False)
        return case

    @staticmethod
    def _empty(out, case_dir):
        """Make out an empty directory, after checking that it neither holds nor lies in the case directory."""
        resolved, case_dir = out.resolve(), case_dir.resolve()
        if resolved == case_dir or case_dir in resolved.parents or resolved in case_dir.parents:
            pytest.fail(f"the output directory {out} overlaps the case directory {case_dir}", pytrace=False)
        if out.is_symlink() or out.is_file():
            out.unlink()
        elif out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)

    def _judge(self, rc, case, out, done):
        kind, timing = rc.row.kind, out / TIMING_FILE

        def fail(what):
            pytest.fail(f"{what}\n{done.describe()}", pytrace=False)

        if done.timed_out and done.exited is not None:
            fail(f"the runner exited {done.exited} but a process in its group still holds its output: read until "
                 f"--runner-timeout {self.timeout:g} s, then the group was ended (no device was reset)")
        if done.timed_out:
            fail(f"the run took longer than --runner-timeout {self.timeout:g} s (no device was reset)")
        sentinel = SENTINEL.format(op=rc.row.op, variant=rc.row.variant)
        if done.returncode == 2:
            lines = done.stderr.splitlines()
            if not lines or lines[-1] != sentinel:
                fail(f"exit 2 without the sentinel {sentinel!r} as the last line of stderr (Q11)")
            if kind not in NOT_IMPLEMENTABLE_KINDS:
                fail(f"exit 2, not implemented, from kind {kind}: the skeleton implements it for every op")
            if timing.exists():
                fail(f"exit 2, not implemented, but {TIMING_FILE} was written (it marks a complete run)")
            pytest.xfail(sentinel)
        if done.returncode != 0:
            fail("the run failed" + (f" ({TIMING_FILE} was written)" if timing.exists() else ""))
        if kind == "stub":
            fail(f"exit 0 from kind stub: a stub exits 2 with {sentinel!r} (Q11)")

        problems = self._file_problems(rc, case, out)
        if timing.is_file():
            problems += timing_problems(timing.read_text(encoding="utf-8", errors="replace"), rc, case.name,
                                        self.warmup, self.iters)
        problems += self._output_problems(rc, case, out)
        if problems:
            fail("\n".join(problems))

    @staticmethod
    def _file_problems(rc, case, out):
        wanted = {f"{name}.npy" for name in case.outputs} | {TIMING_FILE}
        present = {path.name for path in out.iterdir()}
        missing = sorted(wanted - present)
        extra = sorted(present - wanted - set(OUTPUT_DIRECTORIES.get(rc.backend, ())))
        not_files = sorted(name for name in wanted & present if not (out / name).is_file())
        problems = [f"missing {name} in {out}" for name in missing]
        problems += [f"{name} is not a regular file, in {out}" for name in not_files]
        problems += [f"unexpected {name} in {out} (a run writes <output>.npy per expected output and "
                     f"{TIMING_FILE})" for name in extra]
        if not (missing or not_files):
            # The strict order (timing.json written after every output) is not observable here: see the module
            # docstring. A timing.json older than an output was certainly written before it.
            written = (out / TIMING_FILE).stat().st_mtime_ns
            older = [name for name in sorted(wanted - {TIMING_FILE}) if (out / name).stat().st_mtime_ns > written]
            problems += [f"{TIMING_FILE} is older than {name}: it must be written last (Q10 (c))" for name in older]
        return problems

    def _output_problems(self, rc, case, out):
        problems = []
        for name in case.outputs:
            path = out / f"{name}.npy"
            if not path.is_file():
                continue  # reported by _file_problems
            try:
                actual = np.load(path, allow_pickle=False)
            except (OSError, ValueError) as error:
                problems.append(f"{name}.npy cannot be read: {error}")
                continue
            try:
                refs = case_files.refs(case, name)
            except (OSError, ValueError) as error:
                problems.append(f"{name}: the expected output cannot be read: {error}")
                continue
            problems += [f"{name}: {problem}" for problem in self._judge_output(rc, name, actual, refs)]
        return problems

    def _judge_output(self, rc, name, actual, refs):
        kind, row = rc.row.kind, rc.row
        if kind == "passthrough":
            result = compare(actual, refs, EXACT)
            return [] if result.ok else [f"not the fp32 expected output bit for bit: {_result(result)}"]
        if actual.dtype != np.float32 or actual.shape != refs.fp32.shape:
            return [f"{actual.dtype} {actual.shape}, not float32 {refs.fp32.shape}"]
        if kind == "zeros":
            if actual.any():
                return [f"{np.count_nonzero(actual)} of {actual.size} elements are not 0"]
            problems = []
            try:
                tol = lookup(rc.backend, row.precision, row.determinism, row.op, name)
            except KeyError as error:
                problems.append(f"no tolerance for the zeros check: {error.args[0]}")
            else:
                result = compare(actual, refs, tol)
                if result.reason != "tolerance":
                    problems.append(f"compare() must fail the zeros output as 'tolerance' under the runner's own key "
                                    f"({rc.backend}, {row.precision}, {row.determinism}), {tol}: {_result(result)}"
                                    + (" (this case cannot catch a kernel that writes zeros)" if result.ok else ""))
            result = compare(actual, refs, EXACT)
            if result.reason != "bitwise":
                problems.append(f"compare() must fail the zeros output as 'bitwise' under EXACT: {_result(result)}")
            return problems
        if kind == "passthrough_bf16":
            if not np.isfinite(actual).all():
                return [f"{np.count_nonzero(~np.isfinite(actual))} elements are NaN or Inf"]
            self.record.bf16.append((rc.id, name, compare(actual, refs, EXACT)))
            return []
        # kernel
        try:
            tol = lookup(rc.backend, row.precision, row.determinism, row.op, name)
        except KeyError as error:
            return [f"no tolerance: {error.args[0]}"]
        result = compare(actual, refs, tol)
        return [] if result.ok else [f"compare() under {tol}: {_result(result)}"]


@pytest.fixture(scope="session")
def conftest_module():
    """This module, for the harness's own tests of its functions (tests/test_runner_case.py)."""
    return sys.modules[__name__]


@pytest.fixture(scope="session")
def harness(request):
    options = request.config.stash[OPTIONS]
    return Harness(options.out_dir, options.warmup, options.iters, options.timeout, options.allow_missing,
                   request.config.stash[RECORD])


@pytest.fixture
def listed(request, registry_backend, runner_lists, harness):
    """A function returning the Discovery of registry_backend when its `list` succeeded. The test calls it, so that
    in place of a missing runner the test fails (a skip with --allow-missing-backend) and in place of a failed
    `list` it fails, as failures of the test, not errors of its setup."""

    def get():
        found = runner_lists[registry_backend]
        if found.problem is not None:
            harness.stand_in(request.node.name, found.problem, found.missing)
        return found

    return get


# ---------------------------------------------------------------------------------------------------
# Summary.


def pytest_terminal_summary(terminalreporter, config):
    record = config.stash.get(RECORD, None)
    if record is None:
        return
    if record.missing:
        skipped = sum(1 for _, _, skip in record.missing if skip)
        failed = len(record.missing) - skipped
        terminalreporter.section("missing runners and cases")
        tests = "1 test stands" if len(record.missing) == 1 else f"{len(record.missing)} tests stand"
        terminalreporter.write_line(f"{tests} for a missing runner or missing cases: {skipped} skipped "
                                    f"(--allow-missing-backend), {failed} failed")
        by_problem = {}
        for id, problem, skip in record.missing:
            by_problem.setdefault(problem, []).append(f"{'SKIPPED' if skip else 'FAILED'} {id}")
        for problem, tests in by_problem.items():
            terminalreporter.write_line(f"  {problem}:")
            for test in tests:
                terminalreporter.write_line(f"    {test}")
    if record.bf16:
        terminalreporter.section("passthrough_bf16 error (against the fp32 expected output; reported, not judged)")
        terminalreporter.write_line(f"{'test':<60} {'output':<8} {'max_abs':>10} {'max_rel':>10} {'differ':>16}")
        for id, name, result in record.bf16:
            terminalreporter.write_line(f"{id:<60} {name:<8} {result.max_abs:>10.3g} {result.max_rel:>10.3g} "
                                        f"{f'{result.n_over}/{result.n_total}':>16}")
