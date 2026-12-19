"""The dump check of the session, and discovery, parametrisation and outcomes of the runner tests (CONTEXT §1.5,
§1.7, §6, §7, §8).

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

0. The dump check, once, when the session starts: before anything is collected, so before any test reads a case,
   ref/dump_check.check_tree() checks the cases directory as `uv run python -m ref.dump --check <cases>` does
   (every manifest rule, the files against the manifests and ref/case_spec.py, environment.json, and the values:
   finite, not all zero, the in-place rules, the fp32 files within ref/fp32_bounds.py's bounds of the fp64
   files). It adds about 6 s to a session on the whole dump (batch sizes 100 and 128). One line reports it, e.g.
   "ref.dump --check <cases>: no violation, 64 case directories checked in 5.4 s". Any violation stops the
   session (exit 2, interrupted): no test runs against that directory, and the message shows the first
   DUMP_CHECK_SHOWN violations, their count, and the command that prints them all; a check that cannot run (an
   exception) stops it the same way. The check's notes (environment.json records another environment than this
   one) are information, not failures: the summary section "dump check notes" prints them. No check under
   --collect-only, nor when the cases directory is missing, not a directory, or empty (no entry at all): the line
   says so, and the tests that read the cases fail on "no cases" (step 2 for the runner tests). No option turns
   the check off.
1. Discovery, once per session, when a test that needs the runners is collected (test_runner_case: its
   parameters) or set up (tests/test_registry.py, fixture runner_lists); never for a session without them, such
   as `uv run pytest tests/test_dump.py`. Each requested backend's runner file is looked for. Then, before any
   runner is started, scripts/device_check.py checks the hardware backends (cuda, vk, tt) whose runner is there,
   once, read only (CONTEXT §1.7); a backend whose runner is missing starts nothing and is not checked, and fake
   is never checked. If a device is busy (scripts/device_check.py's rules: for the RTX 3090 any process on it
   outside the display family, Xorg, gnome-shell and rustdesk) or its state cannot be read, or the check cannot run,
   the session stops (exit 2, interrupted) with the check's output, and no runner is started, not even `list`
   (tests/test_session_device_check.py). The check is of that moment; start a session through scripts/with_device.py,
   which checks just before it starts. Three windows stay open: a process that takes the card later in the session,
   one that takes it in the seconds between the wrapper's check and the session's own, and two wrappers started
   together, which can both pass (the wrapper holds no lock). Then each runner's `list` is called, and for bk_tt
   (DESCRIBED_BACKENDS) after it the argument-less `describe` (describe_problem), never for the other runners. The
   results (Discovery) are kept on the config; the session fixture runner_lists hands the same results to
   tests/test_registry.py. The device check runs just before the first runner starts, not when the session
   starts, so that a session that starts no runner reads no device. A missing runner of a hardware backend fails
   with the way to build it and the CPU-only command, `uv run pytest --backends=fake` (README, "CPU-only checks").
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
   kind precision determinism" (fails always), and tt/describe-error for a bk_tt whose `describe` failed, printed
   more than LIST_OUTPUT_LIMIT bytes, a line that is not "<op> <variant> <key>: <value>" or a key twice, or does not
   describe exactly the listed (op, variant) pairs with the listed kinds (fails always; nothing falls back to the
   original cases). Each bk_tt parameter carries its variant's `describe` entry (RunnerCase.description). No
   parameter at all (no backend requested) is a collection error (empty_parameter_set_mark = fail_at_collect,
   pyproject.toml). The tests of tests/test_registry.py,
   test_runner_cli.py, test_runner_bad_cases.py and test_runner_iterations.py take one parameter per requested
   backend (fixture registry_backend); for a backend whose runner file is missing, the first of them in each
   module stands for the missing runner (missing as above) and the others are deselected, their number shown in
   the summary section "missing runners and cases" (one_stand_in_per_module), so that a missing runner is one
   failure per module and not one per test.
3. Each parameter runs its runner once (Harness.check):
   `<runner> run <op> --variant <v> --case <case dir> --out <out dir> --warmup <w> --iters <i>`, and the
   outcome follows the table below. The case dir is the case's own, except for a bk_tt variant whose `describe`
   entry gives an input (an in-place one included) the format Float16_b: that variant runs on a derived case
   (ref/bf16_case.py, made once per session under <out-dir>/bf16_cases/<op>/<case>/<key>/ by the Harness's
   DerivedCases): the same manifest, its Float16_b inputs rounded to bfloat16 by ref/bf16_case.py's round_to_bf16,
   the harness's one rounding to bfloat16 (the runner gets values bfloat16 represents exactly and rounds nothing),
   the other inputs and the params as they are, and its expected outputs recomputed from those inputs by the
   reference (kind passthrough_bf16: the fp32 files of its Float16_b outputs rounded instead, nothing recomputed). A
   stub runs on the case's own directory. A `describe` entry that gives no case to run on (no format, a format
   that does not fit a tensor's dtype, a tensor the case does not have) fails the parameter. The out dir is
   <out-dir>/<backend>/<op>/<variant>/<case>/ (named after the case's own directory). The harness guarantees
   the runner an empty directory there; a runner's own clean-up at start is not relied on. Before the run,
   whatever is at that path is removed: a file or a symbolic link (the link, not what it points to), or a
   directory with everything in it (files, sub-directories, links, read-only entries; a directory without
   write or search permission is made writable first), left by a run of the same case that passed, failed or
   timed out, in this session or an earlier one. Then the harness creates the directory and checks, immediately
   before the runner starts, that it is an empty directory of its own; if it cannot, the parameter fails. So a
   file the run did not write is missing, whatever an earlier run left there.

Outcomes (Harness.check; "fails" attaches the command, the exit code and the last lines of stderr). A runner's
stdout and stderr are read as they come and only their last OUTPUT_TAIL_BYTES are kept (Tail), however much it
prints; the last line of stderr is the true last line (the sentinel), or none if it is longer than that.

- timeout (--runner-timeout): fails. The runner starts in a session of its own, so its process group holds it
  and its children only; on timeout that group gets SIGTERM, then SIGKILL after KILL_GRACE_S. Nothing else is
  signalled and no device is reset. When the runner itself had ended and only a process left in its group held
  its output open, the failure says so ("the runner exited N but a process in its group still holds its
  output").
- exit 2 with `BK_NOT_IMPLEMENTED op=<op> variant=<v>` (this run's op and variant) as the last line of stderr:
  xfail for the kinds stub and kernel (CONTEXT §1.5, §7: exit 2 is "not implemented", and a usage error is
  exit 1 like every other error). The sentinel is required because a runner whose argument parser exits 2 on a
  usage error by its own default (an unmodified argparse does) must not be taken for "not implemented". A
  skeleton kind (passthrough, passthrough_bf16, zeros) is the harness's own and exit 2 fails it; so does a
  timing.json left by an exit 2.
- exit 2 without that sentinel as the last stderr line, exit 1, any other exit code, death by a signal: fails.
- exit 0 of kind stub: fails.
- exit 0 otherwise: the output directory holds exactly <name>.npy for every expected output of the manifest,
  timing.json, and for a kernel listed nondet <name>.min.npy and <name>.max.npy for every output (ENVELOPES; a
  missing one fails, and so does one from any other run) (backend tt may also leave the directory tt_profiler,
  where bk_tt points the device profiler's files, TT_METAL_PROFILER_DIR, so that they stay with the run);
  timing.json meets the schema (timing_problems) and is not older than any of those files; then by kind:
  - passthrough: every output equals the fp32 expected output bit for bit (compare with EXACT);
  - zeros: every output is float32 of the manifest shape and all zero, and compare() fails it as "tolerance"
    under the runner's own key for that output (lookup with the output's precision, judged_precision below, and
    the list's determinism; BatchNorm's entries judge against the fp64 file) and as "bitwise" under EXACT; a missing
    key fails;
  - passthrough_bf16: every output float32 of the manifest shape and finite; its error against the case's own fp32
    file is reported in the summary section "passthrough_bf16 error", not judged; on a derived case (bk_tt) every
    output must also equal the derived case's fp32 file (the original rounded to bfloat16) bit for bit (EXACT): the
    device's round trip of values bfloat16 represents exactly loses nothing;
  - kernel: compare() passes for every output under lookup(backend, precision, determinism, op, output,
    variant=<variant>): the variant's override in tests/tolerances.py's OVERRIDES where it has one for that
    output, else the table's entry (a failure under an override names it and the entry it replaces); a missing
    key or table entry fails. precision is the output's (judged_precision): for cuda, vk and fake the list's; for
    bk_tt the one of the output's own registered format (decided by the repository owner: a Float32 output under ("tt",
    "fp32", "det"), TT_FP32; a Float16_b output under ("tt", "bf16", "det"), TT_BF16; tests/tolerances.py,
    tt_precision),
    so the outputs of one variant may be judged under different tables, and a failure names the output's format
    and key. For a kernel listed nondet the same Tol judges <name>.npy (the last launch's output),
    <name>.min.npy and <name>.max.npy (each element's minimum and maximum over every launch, NaN where a launch
    gave a value that is not finite), and a failure names the file. A kernel's tolerance is an isclose bound (EQUAL
    included; never EXACT, which is bitwise and passthrough's alone): it accepts, per element, an interval of values
    around the expected one, so every launch is within it exactly when the minimum and the maximum are: the
    envelope judges every launch, warm-up launches included, where <name>.npy alone judges the last. (A
    kernel listed det is held to the same by the runner itself, which fails a launch whose output differs from the
    first launch's in any bit.) The skeleton kinds never use an override. A kernel that ran on a derived case is
    judged against the derived case's expected outputs, the reference recomputed from its rounded inputs (a failure
    says so); how far that reference moved from the case's own goes to the summary section "bfloat16 inputs".

The case manifest is read before the run and must have exactly CONTEXT §6's eight keys (a missing or any other
key fails the parameter), name the op and the case directory, and have expected-output entries of exactly the
keys fp64, fp32, shape.

The summary (SUMMARY_SECTIONS, each printed only when it has something to report): "missing runners and cases" (the
parameters that stand for them, skipped or failed, the number of tests deselected for a missing runner, each
requested backend whose runner is missing and of which the selection (-k, -m, --deselect) left no test, as a
statement and not a failure, and the CPU-only command, once, when a hardware runner is missing; under
--collect-only, which runs nothing, the number of collected tests that would stand for them);
"passthrough_bf16 error"; "bfloat16 inputs" (per kernel output judged against a derived case: the largest
|recomputed fp64 - original fp64|, information); "kernel outputs" (per kernel output judged, every backend: at the
element where |a - e| / limit is largest, |a - e|, the tolerance's limit and their ratio, information: a ratio above 1
fails); "tt kernels: the must-fail computations their registered formats' limits do not catch" (per bk_tt kernel
whose outputs were judged: its formats, each output's key, and each must-fail computation of tests/fp32_candidates.py
that the limits its formats select do not catch in some instance, in the model of those formats over the pinned
measurements' seeds and batch sizes, "uncaught (must fail): <computation> on <case label> (<output>, <format>, <key>,
ratio r, k of n instances)", or "uncaught: none"; information, computed when the summary is printed: about 4 s for
op00_saxpy); "dump check notes" (step 0);
"tolerance overrides", in every session in which tests/tolerances.py has one (tolerances.overrides()), whether or
not a test of its variant ran: per override its key, op, variant and output, its bound and the table's entry it
replaces, its reason; whether a runner of this session lists the variant as a kernel under that key ("used"; "not
used by any listed variant"; "backend not requested"; "not known" when no runner was listed in the session); and
what the candidate tests (tests/test_tolerances.py, through the session fixture override_report) found its bound to
accept that the table's entry rejects, "admits (<role>): <computation> on <case> (<output>, ratio r)", the role what
the computation is under the table (tests/fp32_candidates.py: "must fail under the table", listed first, "not
detectable under the table", "a correct computation the table rejects"), or that none was recorded, or "not
evaluated in this session" when no candidate test ran. Information, not failures: an override is how a correct but
less accurate algorithm is registered, and the summary makes what it admits visible.

The runner contract: CONTEXT §7 (the commands, the outputs, the exit codes 0, 1, 2, the timers), and these rules
of this harness, which the outcomes above judge and which the runners and other files follow by this docstring:

- `list` prints one line per registered (op, variant): "op variant kind precision determinism", five fields
  separated by single spaces (parse_list); op, variant and precision of letters, digits and _; kind one of KINDS
  (stub: a placeholder that exits 2; passthrough, passthrough_bf16, zeros: the skeleton variants of the same
  name; kernel: a kernel); determinism det or nondet (nondet: the order of additions can change between runs,
  e.g. atomics; CONTEXT §8). tests/test_registry.py checks the list against ref/case_spec.py's OPS. For bk_tt the
  precision is a display value its formats fix (tests/tolerances.py, tt_listed_precision): bf16 when any tensor of
  the variant is Float16_b by its `describe` entry, fp32 otherwise; a variant listed otherwise fails each of its
  parameters before it runs (Harness._formats). Its outputs are judged under their formats' keys, not under it.
- `describe` (bk_tt only; DESCRIBED_BACKENDS), without arguments: exit 0 and one line per key of every listed (op,
  variant), "<op> <variant> <key>: <value>" (ref/bf16_case.py, parse_described: op and variant of letters, digits
  and _, the key of letters, digits, _ and ., one space between op, variant and key, ": " before a non-empty value;
  no key twice for a pair), with at least the key kind (the list's kind) and, for every kind but stub, format (the
  format of the float32 tensors: Float32 or Float16_b) and format.<tensor> for a tensor of its own format (a float32
  tensor Float32 or Float16_b, an int32 tensor Int32); other keys (math_fidelity, view, padding.<tensor>) are not
  read here. The pairs described are exactly the pairs listed. bk_tt rounds nothing: given a Float16_b input that
  bfloat16 does not represent exactly, it exits 1 (the harness gives it only exact values, through a derived case).
- A run that is not implemented exits 2 with SENTINEL, `BK_NOT_IMPLEMENTED op=<op> variant=<v>`, as the last
  line of stderr, and writes no timing.json.
- timing.json (timing_problems): exactly CONTEXT §7's keys, and "spec" for bk_vk only (spec_problems): the
  specialization constants that the run's pipelines were created with (bk_vk's --spec), an object whose keys are
  shader names and whose values are objects of decimal specialization constant ids (0 to 4294967295) to a number or
  true or false, {} for a run of a kind other than kernel (no pipeline); backend, op and variant those of the run,
  case the case directory's name; for bk_cuda and bk_vk with a device timer, "measure" (whether --measure turned
  measurement mode on; the harness never passes it), "power_state" and "comparable" (power_problems: comparable
  certifies that the memory clock at every timed launch was observed and at least 0.97
  of the card's maximum, not the core clock, nor the absence of a short drop: NVML's readings refresh only about
  every half second, so a drop to a lower state that lasts less than one refresh, between samples or within one,
  is not seen, and such a run can still be recorded comparable; absent from every run that times nothing, and from
  every other runner's); warmup
  the --warmup given, an int; timer: for a kernel the backend's device timer (DEVICE_TIMERS), for every other
  kind "none". With "none", iters_ms is [], median_ms and host_wall_ms are null; with a device timer, iters_ms
  holds --iters finite times >= 0, median_ms is their median (within MEDIAN_TOLERANCE_MS), host_wall_ms a
  finite number >= 0. timing.json is written after every output: it marks a complete run.
- The output directory holds exactly <name>.npy per expected output and timing.json, and for a kernel listed
  nondet <name>.min.npy and <name>.max.npy per output (float32, the output's shape: the minimum and the maximum of
  each element over every launch, warm-up launches included, NaN where any launch gave a value that is not
  finite); bk_tt may add tt_profiler.

Known limits (not changed here): collecting tests/test_runner_case.py starts the device
check and each present runner's `list`, which its parameters need, even when -k or --collect-only selects no
test that runs on a device; a child of a runner that leaves the process group with setsid survives a timeout
(and can still write into its output directory after the harness has emptied it for a later run of the same
case); a runner that writes outside its output directory is not detected; a session in which
--allow-missing-backend skips every runner test exits 0; xfail_strict = true does not reach the runner tests,
whose xfails are pytest.xfail() calls, not markers; with a hardware backend whose runner lists only some ops, a
problem in a case of an op no runner lists is not reported by tests/test_runner_case.py but by the whole-dump
assertions of tests/test_harness_negative.py and tests/test_tolerances.py, so running the runner-case file alone
can miss it; a runner that exits but leaves a child in its process group holding its stdout or stderr is read
until --runner-timeout before it fails (the wait is the whole timeout); the tests that need a directory outside
the repository tree (tests/test_runner_case.py, fixture outside) are skipped, with the reason shown, when neither
pytest's base temp nor the system temp lies outside every pytest project (a pytest configuration file in it or
above it: this repository's, or that of a project the repository or its copy sits in).
tests/case_files.dump_problems() compares the cases with the spec by names, interface (inputs, outputs, params)
and the files present; it does not read the arrays (values, finiteness, all-zero outputs, the in-place rules,
the fp32 bounds), their .npy headers, environment.json or the other manifest values (seed, ref_commit, layout).
The session's dump check (step 0) checks those, so no test runs against cases that fail them, and the values are
not left to the CI workflow's own `ref.dump --check` step. Its limits: it adds its time (about 6 s on the whole
dump) to every session with cases, also one that reads no case (`uv run pytest tests/test_compare.py`); it sees
the directory as it is when the session starts, not a change made during the session; it bounds each fp32 file
against its fp64 file and does not compare bits, so a change within the bound passes it and every test (two ulps
of one element of op03_bn_fwd/benign_b128/out.f32.npy were tried; only a byte comparison of the cases directory
with a fresh dump sees such a change, and nothing runs one automatically: the CI workflow's determinism step
compares two dumps it makes in the same job, not a cases directory changed after it was dumped); and a dump that
lacks a case of a batch size it has (a missing-case violation) stops the session, so --allow-missing-backend makes
missing cases a skip only for a missing or empty cases directory and for a batch size of
tests/case_files.DUMP_BATCHES that was not dumped at all. Each of tests/runner_options.py and this file refuses a
session without the other, but a session that disables both (`-p no:tests.runner_options --noconftest`, or -c
with another configuration and --noconftest) loads nothing of the harness and runs the tests with no dump check.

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
import stat
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from ref.bf16_case import Bf16CaseError, DerivedCases, op_interface, parse_described, tensor_formats
from ref.case_spec import BACKENDS as HARDWARE_BACKENDS
from ref.dump_check import check_tree
from tests import case_files, tolerances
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
SENTINEL = "BK_NOT_IMPLEMENTED op={op} variant={variant}"  # the last stderr line of a run that is not implemented
CPU_ONLY_COMMAND = "uv run pytest --backends=fake"  # README, "CPU-only checks": no GPU, no Tenstorrent card

DUMP_CHECK_COMMAND = "uv run python -m ref.dump --check"  # prints every violation of a cases directory
DUMP_CHECK_SHOWN = 20  # the violations a session stopped by the dump check prints

MANIFEST_KEYS = ("op", "case", "seed", "ref_commit", "layout", "inputs", "expected", "params")  # CONTEXT §6
EXPECTED_KEYS = ("fp64", "fp32", "shape")
TIMING_FILE = "timing.json"
ENVELOPES = {"min": "the minimum over every launch", "max": "the maximum over every launch"}  # <name>.<key>.npy
TIMING_KEYS = ("backend", "op", "variant", "case", "timer", "warmup", "iters_ms", "median_ms", "host_wall_ms")
DEVICE_TIMERS = {"cuda": "cudaEvent", "vk": "vk_timestamp", "tt": "tt_device_profiler"}  # CONTEXT §7's timers
SPEC_BACKENDS = ("vk",)  # timing.json has "spec", {"<shader>": {"<id>": value}} (spec_problems), for bk_vk only
# timing.json of a timed bk_cuda or bk_vk run: the card's state (common/include/bk/power_state.h), and whether every
# sample at the timed launches counted (was late enough to show the state since the run began) and had a memory clock
# of at least MIN_MEM_CLOCK_RATIO of the card's maximum. It certifies the memory clock only, not the core clock: a
# kernel bound by arithmetic can still differ between two comparable backends. It qualifies the times only: no
# comparison of outputs and no verdict of the tests here depends on "comparable".
POWER_STATE_BACKENDS = ("cuda", "vk")
POWER_KEYS = ("reason", "max_mem_clock_mhz", "max_core_clock_mhz", "min_mem_clock_ratio", "samples", "counted",
              "before", "after", "mem_clock_mhz_min", "mem_clock_mhz_max", "core_clock_mhz_min", "core_clock_mhz_max",
              "lead_in", "lead_in_ms", "busy_stretches", "extra_warmup_launches", "processes_before", "processes_after",
              "processes_reason")
SAMPLE_KEYS = ("pstate", "mem_clock_mhz", "core_clock_mhz", "counted")
PROCESS_KEYS = ("name", "type", "used_memory_mib")  # one process on the card, measurement mode (bk/power_state.h)
PROCESS_TYPES = ("graphics", "compute", "compute+graphics")
# bk/power_state.h's kBaselineProcesses (with its basis there): the processes, graphics only, a measured run may share
# the card with and stay comparable. Not the correctness runs' display family (scripts/device_check.py).
PROCESS_BASELINE = ("Xorg", "gnome-shell")
LEAD_IN = re.compile(r"reached|timed out|unavailable \(.+\)|off")  # what the lead-in did (common/include/bk/driver.h)
MIN_MEM_CLOCK_RATIO = 0.97  # bk/power_state.h's kMinMemClockRatio (PROVISIONAL there, with its basis)
SPEC_ID = re.compile(r"0|[1-9][0-9]{0,9}")  # a specialization constant id in decimal (at most 2**32 - 1, spec_problems)
OUTPUT_DIRECTORIES = {"tt": ("tt_profiler",)}  # TT_METAL_PROFILER_DIR=<out_dir>/tt_profiler
# median_ms against the median of iters_ms: both are printed by the runner, so they may differ in the last digit
# printed. 1e-6 ms is 1 ns, below the CUDA event resolution (about 0.5 us).
MEDIAN_TOLERANCE_MS = 1e-6

KILL_GRACE_S = 5.0  # after SIGTERM to a timed-out runner's group, the time before SIGKILL
OUTPUT_TAIL_BYTES = 64 * 1024  # kept of a run's stdout and of its stderr: the failure message and the sentinel
LIST_OUTPUT_LIMIT = 1024 * 1024  # a `list` (or `describe`) that prints more on stdout is a list-error (describe-error)
# The backends whose runner describes its variants' device formats (`describe`, step 1) and whose variants with
# bfloat16 inputs run on derived cases (ref/bf16_case.py; Harness.check): bk_tt alone.
DESCRIBED_BACKENDS = ("tt",)
DERIVED_CASES_DIRECTORY = "bf16_cases"  # <out-dir>/bf16_cases/<op>/<case>/<key>/: the session's derived cases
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
# The dump check (module docstring, step 0).


def _write_line(config, line):
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(line)


def _plural(count, noun, plural=None):
    return f"{count} {noun if count == 1 else plural or noun + 's'}"


def dump_check(config):
    """ref.dump --check on the session's cases directory (module docstring, step 0): one line when it passes or is
    not run, its notes into the Record for the summary; pytest.exit (exit 2) on a violation or when it cannot run."""
    if config.getoption("collectonly"):
        return
    root = config.stash[OPTIONS].cases_dir
    shown = f"ref.dump --check {root}"
    stop = "the session is stopped before any test reads the cases (CONTEXT §1.5)"
    try:
        why_not = ("missing" if not root.exists() else "not a directory" if not root.is_dir()
                   else None if any(root.iterdir()) else "empty")
        if why_not is not None:
            _write_line(config, f"{shown}: not run, the cases directory is {why_not} (the tests that read the cases "
                                f"fail on that)")
            return
        started = time.monotonic()
        violations, _, count, notes = check_tree(root)
    except Exception as error:  # the check itself failed (unreadable files, a bug): nothing can rely on the cases
        pytest.exit(f"{shown} could not run ({type(error).__name__}: {error}); {stop}",
                    returncode=pytest.ExitCode.INTERRUPTED)
    config.stash[RECORD].dump_notes.extend(notes)  # also when the session stops: the summary still prints them
    checked = f"{_plural(count, 'case directory', 'case directories')} checked in {time.monotonic() - started:.1f} s"
    if violations:
        more = len(violations) - DUMP_CHECK_SHOWN
        everything = f"`{DUMP_CHECK_COMMAND} {shlex.quote(str(root))}` prints them all"
        lines = [f"{shown}: {_plural(len(violations), 'violation')}, {checked}; {stop}",
                 *(f"    {violation.line()}" for violation in violations[:DUMP_CHECK_SHOWN]),
                 f"    ... {more} more; {everything}" if more > 0 else f"    {everything}"]
        pytest.exit("\n".join(lines), returncode=pytest.ExitCode.INTERRUPTED)
    _write_line(config, f"{shown}: no violation, {checked}"
                        + (f"; {_plural(len(notes), 'note')} in the summary" if notes else ""))


@pytest.hookimpl(wrapper=True)
def pytest_collection(session):
    """The dump check runs before anything is collected: test modules and parameters read the cases."""
    dump_check(session.config)
    return (yield)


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
    pid: int | None = None  # the runner's pid, also the id of its process group (start_new_session)
    # Each os.killpg to that group, in order: (signal number, "delivered", "ProcessLookupError" (no member left) or
    # "PermissionError", time.monotonic() when it returned); empty for a run that ended by itself.
    signals: tuple = ()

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


def _signal_group(process, signum, sent):
    """Send signum to the process group the runner leads: start_new_session made its id the runner's pid, which
    stays reserved while any member lives, so the signal reaches the runner and its children and nothing else. Appends
    (signum, outcome, time) to sent (Completed.signals); a PermissionError is raised after it is recorded."""
    try:
        os.killpg(process.pid, signum)
        sent.append((signum, "delivered", time.monotonic()))
    except ProcessLookupError:  # the whole group has exited
        sent.append((signum, "ProcessLookupError", time.monotonic()))
    except PermissionError:
        sent.append((signum, "PermissionError", time.monotonic()))
        raise


def _end_group(process, grace, output, sent):
    """SIGTERM to the group, SIGKILL after grace seconds (also to children that outlived the runner), then read
    what is left of the output for at most grace seconds. Each signal's outcome is appended to sent."""
    _signal_group(process, signal.SIGTERM, sent)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process, signal.SIGKILL, sent)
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
    finished, exited, sent = False, None, []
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
            _end_group(process, grace, output, sent)
    except BaseException:  # interrupted (Ctrl-C): leave no runner behind
        _end_group(process, grace, output, sent)
        raise
    finally:
        output.selector.close()
        process.stdout.close()
        process.stderr.close()
    return Completed(command, process.returncode if finished else None, output.stdout.text(), output.stderr.text(),
                     time.monotonic() - started, output.stdout.bytes, output.stderr.lines, output.note, exited,
                     process.pid, tuple(sent))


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
    """The rows of a runner's `list` output, one "op variant kind precision determinism" per line, the fields
    separated by single spaces; ValueError naming the first line that is not."""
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
    there; stage: which command the problem came from, "list" or "describe"). For a backend of DESCRIBED_BACKENDS
    also its argument-less `describe`: described, {(op, variant): ((key, value), ...)} for every listed (op,
    variant) (describe_problem)."""

    backend: str
    runner: Path
    command: tuple[str, ...] | None = None
    list_run: Completed | None = None
    rows: tuple[ListRow, ...] = ()
    problem: str | None = None
    missing: bool = False
    described: dict | None = None
    stage: str = "list"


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
                   f"or give --build-dir or ${BUILD_DIR_VARIABLE}; for the CPU-only checks, without a GPU or "
                   f"the Tenstorrent card: `{CPU_ONLY_COMMAND}`")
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
    if backend not in DESCRIBED_BACKENDS:
        return Discovery(backend, path, command, list_run, rows)
    try:
        describe_run = run_process([*command, "describe"], options.timeout, stdout_limit=LIST_OUTPUT_LIMIT)
    except OSError as error:
        return Discovery(backend, path, command, list_run, problem=f"`describe` of {path} cannot be started: {error}",
                         stage="describe")
    problem, described = describe_problem(rows, describe_run, path)
    if problem is not None:
        return Discovery(backend, path, command, list_run, problem=problem, stage="describe")
    return Discovery(backend, path, command, list_run, rows, described=described)


def describe_problem(rows, done, path):
    """(None, {(op, variant): ((key, value), ...)}) from a runner's argument-less `describe` (the run done), or
    (the problem, None): the run failed (the problem then also holds the command, its exit and its stderr's tail, as
    a failed `list`'s) or printed more than LIST_OUTPUT_LIMIT bytes, a line is not "<op> <variant> <key>: <value>"
    or repeats a key (ref/bf16_case.py, parse_described), the (op, variant) pairs differ from the list's, or a
    pair's kind is missing or not the list's."""
    what = f"`describe` of {path}"
    if done.returncode != 0:
        return (f"{what} failed (bk_tt describes every listed variant; the harness reads the formats of its tensors "
                f"from it): {done.describe()}"), None
    if done.stdout_bytes > LIST_OUTPUT_LIMIT:
        return f"{what} printed {done.stdout_bytes} bytes, more than {LIST_OUTPUT_LIMIT}", None
    try:
        described = parse_described(done.stdout)
    except ValueError as error:
        return f"{what}: {error}", None
    listed = {(row.op, row.variant): row.kind for row in rows}
    missing = [" ".join(pair) for pair in listed if pair not in described]
    extra = [" ".join(pair) for pair in described if pair not in listed]
    if missing or extra:
        return (f"{what} does not describe what `list` lists: "
                + "; ".join(part for part in (missing and f"not described: {', '.join(missing[:5])}"
                                              + (f" and {len(missing) - 5} more" if len(missing) > 5 else ""),
                                              extra and f"not listed: {', '.join(extra[:5])}"
                                              + (f" and {len(extra) - 5} more" if len(extra) > 5 else ""))
                            if part)), None
    for pair, kind in listed.items():
        if described[pair].get("kind") != kind:
            return (f"{what}: {' '.join(pair)} has kind {described[pair].get('kind')!r}, `list` says {kind!r}"), None
    return None, {pair: tuple(entry.items()) for pair, entry in described.items()}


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


def missing_runners(config):
    """The requested backends whose runner file is not there (a Discovery's missing), found without starting
    anything."""
    options = config.stash[OPTIONS]
    return {backend for backend in options.backends if not runner_path(backend, options).is_file()}


def _backend_of(item):
    """The backend a test runs on or stands for: its registry_backend parameter, or its test_runner_case parameter's
    backend; None for a test that takes neither."""
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return None
    if "registry_backend" in callspec.params:
        return callspec.params["registry_backend"]
    rc = callspec.params.get("runner_case")
    return (rc.backend or None) if isinstance(rc, RunnerCase) else None


def _stands_for_missing(item, missing):
    """Whether item stands for a missing runner (its backend's runner file is missing) or for missing cases."""
    rc = getattr(getattr(item, "callspec", None), "params", {}).get("runner_case")
    return _backend_of(item) in missing or (isinstance(rc, RunnerCase) and rc.missing)


def pytest_deselected(items):
    """The backends of the tests that a selection (-k, -m, --deselect) leaves out, for the summary section "missing
    runners and cases" (pytest_collection_modifyitems)."""
    if items:
        items[0].config.stash[RECORD].deselected_backends.update(
            backend for backend in map(_backend_of, items) if backend is not None)


def one_stand_in_per_module(config, items):
    """The tests that take a backend through the fixture registry_backend (one parameter per requested backend):
    for a backend whose runner is missing, keep the first of each module and deselect the others. The one kept
    stands for the missing runner in its module (it fails, or skips with --allow-missing-backend, through the
    fixture listed, and the summary counts it), instead of every test of the module failing for the same reason.
    The number deselected is kept for the summary section "missing runners and cases"."""
    missing = missing_runners(config)
    if not missing:
        return
    kept, deselected, seen = [], [], set()
    for item in items:
        callspec = getattr(item, "callspec", None)
        backend = callspec.params.get("registry_backend") if callspec is not None else None
        if backend in missing:
            if (item.path, backend) in seen:
                deselected.append(item)
                continue
            seen.add((item.path, backend))
        kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
        config.stash[RECORD].deselected_for_missing += len(deselected)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """After every other selection (-k, -m, --deselect), so that the test kept for a missing runner is one that runs:
    a device check that stopped the session while test_runner_case was collected (runner_cases) ends the session
    here, before any test runs, with the check's reason; otherwise the requested backends whose runner is missing
    and of which the selection left no test (their tests were all deselected) are recorded for the summary, then
    one_stand_in_per_module, then the number of collected tests that stand for something missing."""
    stopped = config.stash.get(DEVICE_STOP, None)
    if stopped is not None:
        pytest.exit(stopped, returncode=pytest.ExitCode.INTERRUPTED)
    record, missing = config.stash[RECORD], missing_runners(config)
    selected = {_backend_of(item) for item in items}
    record.unselected_missing = [backend for backend in config.stash[OPTIONS].backends
                                 if backend in missing and backend in record.deselected_backends
                                 and backend not in selected]
    one_stand_in_per_module(config, items)
    record.collected_stand_ins = sum(1 for item in items if _stands_for_missing(item, missing))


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
    problem set, what stands in its place (missing: a missing runner, an op without cases or a missing case).
    description: for a backend of DESCRIBED_BACKENDS, the variant's `describe` entry, ((key, value), ...) (its kind
    and formats: Harness.check derives the case it runs on from them); None for the other backends."""

    id: str
    backend: str
    command: tuple[str, ...] | None = None
    row: ListRow | None = None
    case_dir: Path | None = None
    problem: str | None = None
    missing: bool = False
    description: tuple | None = None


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


def _op_params(backend, command, row, root, spec_names, by_entry, description=None):
    """The parameters of one listed (op, variant) of backend (module docstring, step 2), each carrying the
    variant's description (RunnerCase.description)."""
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
    return [dataclasses.replace(param, description=description) for param in params]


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
            name = "no-runner" if found.missing else f"{found.stage}-error"
            params.append(RunnerCase(f"{backend}/{name}", backend, problem=found.problem, missing=found.missing))
            continue
        for row in found.rows:
            description = None if found.described is None else found.described[(row.op, row.variant)]
            params += _op_params(backend, found.command, row, root, spec.get(row.op), by_entry, description)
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
    """The ways a case manifest breaks what the harness relies on: CONTEXT §6's eight keys and no other (CONTEXT
    §6: any other key is an error), op and case those of its directories, expected-output entries of the keys
    fp64, fp32, shape."""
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
    """The ways timing.json breaks CONTEXT §7's keys and the harness's rules for them: the run's names and
    --warmup, the backend's device timer for a kernel ("none" with no times for the other kinds), --iters times
    with their median, and "spec" for bk_vk only."""
    try:
        timing = json.loads(text, parse_constant=_reject_constant)
    except ValueError as error:
        return [f"timing.json is not JSON: {error}"]
    if not isinstance(timing, dict):
        return [f"timing.json is a JSON {type(timing).__name__}, not an object"]
    timed = rc.backend in POWER_STATE_BACKENDS and timing.get("timer", "none") != "none"
    keys = TIMING_KEYS + (("measure", "power_state", "comparable") if timed else ()) + (
        ("spec",) if rc.backend in SPEC_BACKENDS else ())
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
    if rc.backend in SPEC_BACKENDS:
        problems += spec_problems(timing["spec"], rc.row.kind)
    if timed:
        problems += power_problems(timing["power_state"], timing["comparable"], iters, timing["measure"])
    return problems


def _is_count(value):
    """An int, not a bool."""
    return type(value) is int


def power_problems(power, comparable, iters, measure):
    """The ways timing.json's "power_state" and "comparable" break their schema (common/include/bk/power_state.h):
    exactly POWER_KEYS; reason null or a text; the card's maximum clocks and the lowest and highest memory and core
    clocks positive ints or null; the ratio MIN_MEM_CLOCK_RATIO; samples (before the first timed launch and after each)
    and counted ints, both --iters + 1 when reason is null; before and after null or exactly SAMPLE_KEYS (pstate 0 to
    15 or null, clocks positive ints, counted true or false), both set and counted when reason is null, after only
    when every sample was read; the lowest and highest clocks null exactly when no sample counts, and a counted before
    or after between them; lead_in "reached", "timed out" or "unavailable (...)", lead_in_ms a number >= 0,
    busy_stretches and extra_warmup_launches ints >= 0, and with measure (timing.json's "measure", a bool) false the
    lead-in "off", 0 ms, no stretch and no extra launch, with it true a lead-in that is not "off"; processes_before and
    processes_after null or lists of exactly PROCESS_KEYS (name null or a name without "/", type one of PROCESS_TYPES,
    used_memory_mib null or an int >= 0) and processes_reason null or a text: all three null with measure false, and
    with it true processes_reason null exactly when both lists were read and hold only PROCESS_BASELINE processes
    of type graphics, recomputed here; and "comparable" true exactly when reason is null (every sample read and
    counted), the lowest memory clock is at least the ratio times the maximum, and, with measure true,
    processes_reason is null, recomputed here. Only the memory clock decides: the core clocks are recorded, not
    certified."""
    if not isinstance(power, dict) or sorted(power) != sorted(POWER_KEYS):
        return [f'timing.json "power_state" is {power!r}, not an object of exactly {", ".join(POWER_KEYS)}']
    problems = []
    reason = power["reason"]
    if not (reason is None or (isinstance(reason, str) and reason)):
        problems.append(f'timing.json "power_state" "reason" is {reason!r}, not null or a text')
    clocks = ("max_mem_clock_mhz", "max_core_clock_mhz", "mem_clock_mhz_min", "mem_clock_mhz_max", "core_clock_mhz_min",
              "core_clock_mhz_max")
    for key in clocks:
        if not (power[key] is None or (_is_count(power[key]) and power[key] > 0)):
            problems.append(f'timing.json "power_state" "{key}" is {power[key]!r}, not null or an int > 0')
    if power["min_mem_clock_ratio"] != MIN_MEM_CLOCK_RATIO or not _is_number(power["min_mem_clock_ratio"]):
        problems.append(f'timing.json "power_state" "min_mem_clock_ratio" is {power["min_mem_clock_ratio"]!r}, not '
                        f"{MIN_MEM_CLOCK_RATIO} (bk/power_state.h)")
    if not (isinstance(power["lead_in"], str) and LEAD_IN.fullmatch(power["lead_in"])):
        problems.append(f'timing.json "power_state" "lead_in" is {power["lead_in"]!r}, not "reached", "timed out" or '
                        '"unavailable (<why>)"')
    if not (_is_number(power["lead_in_ms"]) and power["lead_in_ms"] >= 0):
        problems.append(f'timing.json "power_state" "lead_in_ms" is {power["lead_in_ms"]!r}, not a number >= 0')
    for key in ("busy_stretches", "extra_warmup_launches"):
        if not (_is_count(power[key]) and power[key] >= 0):
            problems.append(f'timing.json "power_state" "{key}" is {power[key]!r}, not an int >= 0')
    if not isinstance(measure, bool):
        problems.append(f'timing.json "measure" is {measure!r}, not true or false')
    elif not measure and (power["lead_in"], power["lead_in_ms"], power["busy_stretches"],
                          power["extra_warmup_launches"]) != ("off", 0, 0, 0):
        problems.append('timing.json "measure" is false, but "power_state" records measurement mode\'s work: lead_in '
                        f'{power["lead_in"]!r}, lead_in_ms {power["lead_in_ms"]!r}, busy_stretches '
                        f'{power["busy_stretches"]!r}, extra_warmup_launches {power["extra_warmup_launches"]!r}')
    elif measure and power["lead_in"] == "off":
        problems.append('timing.json "measure" is true, but "power_state" "lead_in" is "off"')
    problems += process_problems(power, measure)
    samples, counted = power["samples"], power["counted"]
    if not (_is_count(samples) and 0 <= samples <= iters + 1 and _is_count(counted) and 0 <= counted <= samples):
        problems.append(f'timing.json "power_state" "samples" {samples!r} and "counted" {counted!r}: ints, '
                        f'0 <= counted <= samples <= {iters + 1} (--iters + 1)')
    elif reason is None and not samples == counted == iters + 1:
        problems.append(f'timing.json "power_state" has no "reason" but "samples" {samples} and "counted" {counted} '
                        f"are not both {iters + 1}: every sample read and counted")
    for key in ("before", "after"):
        sample = power[key]
        if sample is None:
            if reason is None:
                problems.append(f'timing.json "power_state" "{key}" is null but there is no "reason"')
            continue
        if not isinstance(sample, dict) or sorted(sample) != sorted(SAMPLE_KEYS):
            problems.append(f'timing.json "power_state" "{key}" is {sample!r}, not null or an object of exactly '
                            f'{", ".join(SAMPLE_KEYS)}')
        elif not (sample["pstate"] is None or (_is_count(sample["pstate"]) and 0 <= sample["pstate"] <= 15)):
            problems.append(f'timing.json "power_state" "{key}" "pstate" is {sample["pstate"]!r}, not null or 0 to 15')
        elif not all(_is_count(sample[name]) and sample[name] > 0 for name in ("mem_clock_mhz", "core_clock_mhz")):
            problems.append(f'timing.json "power_state" "{key}" has a clock that is not an int > 0: {sample!r}')
        elif not isinstance(sample["counted"], bool):
            problems.append(f'timing.json "power_state" "{key}" "counted" is {sample["counted"]!r}, not true or false')
        elif reason is None and not sample["counted"]:
            problems.append(f'timing.json "power_state" "{key}" does not count but there is no "reason"')
    if power["after"] is not None and samples != iters + 1:
        problems.append(f'timing.json "power_state" "after" is set but only {samples!r} of {iters + 1} samples were '
                        "read")
    if problems:
        return problems
    for kind in ("mem", "core"):
        low, high = power[f"{kind}_clock_mhz_min"], power[f"{kind}_clock_mhz_max"]
        if (low is None) != (counted == 0) or (high is None) != (counted == 0):
            problems.append(f'timing.json "power_state": "{kind}_clock_mhz_min" and "{kind}_clock_mhz_max" are set '
                            f'exactly when a sample counts ("counted" {counted})')
        elif low is not None:
            seen = [power[key][f"{kind}_clock_mhz"] for key in ("before", "after")
                    if power[key] is not None and power[key]["counted"]]
            if not (low <= high and all(low <= clock <= high for clock in seen)):
                problems.append(f'timing.json "power_state": the counted {kind} clocks of "before" and "after" {seen} '
                                f'are not within "{kind}_clock_mhz_min" {low} and "{kind}_clock_mhz_max" {high}')
    low = power["mem_clock_mhz_min"]
    expected = (reason is None and samples == counted == iters + 1 and low is not None
                and power["max_mem_clock_mhz"] is not None and low >= MIN_MEM_CLOCK_RATIO * power["max_mem_clock_mhz"]
                and not (measure and power["processes_reason"] is not None))
    if not isinstance(comparable, bool) or comparable != expected:
        problems.append(f'timing.json "comparable" is {comparable!r}; recomputed from "power_state" it is {expected} '
                        f'(every timed sample read and counted, the lowest memory clock {low} at least '
                        f'{MIN_MEM_CLOCK_RATIO} of the maximum {power["max_mem_clock_mhz"]}, and in measurement mode '
                        f'no "processes_reason": {power["processes_reason"]!r})')
    return problems


def outside_baseline(process):
    """Whether a recorded process (PROCESS_KEYS) is outside PROCESS_BASELINE: not named exactly so, or not graphics
    only."""
    return not (process["name"] in PROCESS_BASELINE and process["type"] == "graphics")


def process_problems(power, measure):
    """The ways "processes_before", "processes_after" and "processes_reason" break the schema (power_problems)."""
    problems, lists = [], {key: power[key] for key in ("processes_before", "processes_after")}
    for key, processes in lists.items():
        if processes is None:
            continue
        if not isinstance(processes, list):
            problems.append(f'timing.json "power_state" "{key}" is {processes!r}, not null or a list')
            continue
        for process in processes:
            if not isinstance(process, dict) or sorted(process) != sorted(PROCESS_KEYS):
                problems.append(f'timing.json "power_state" "{key}" holds {process!r}, not an object of exactly '
                                f'{", ".join(PROCESS_KEYS)}')
            elif not (process["name"] is None or (isinstance(process["name"], str) and process["name"]
                                                  and "/" not in process["name"])):
                problems.append(f'timing.json "power_state" "{key}" holds the name {process["name"]!r}, not null or '
                                "an executable's name (no path)")
            elif process["type"] not in PROCESS_TYPES:
                problems.append(f'timing.json "power_state" "{key}" holds the type {process["type"]!r}, not one of '
                                f'{", ".join(PROCESS_TYPES)}')
            elif not (process["used_memory_mib"] is None or (_is_count(process["used_memory_mib"])
                                                             and process["used_memory_mib"] >= 0)):
                problems.append(f'timing.json "power_state" "{key}" holds the memory {process["used_memory_mib"]!r}, '
                                "not null or an int >= 0")
    why = power["processes_reason"]
    if not (why is None or (isinstance(why, str) and why)):
        problems.append(f'timing.json "power_state" "processes_reason" is {why!r}, not null or a text')
    if problems or not isinstance(measure, bool):
        return problems
    if not measure:
        if (lists["processes_before"], lists["processes_after"], why) != (None, None, None):
            problems.append('timing.json "measure" is false, but "power_state" records processes on the card: '
                            f'{lists["processes_before"]!r}, {lists["processes_after"]!r}, {why!r}')
        return problems
    unread = [key for key, processes in lists.items() if processes is None]
    outside = [process for processes in lists.values() if processes for process in processes
               if outside_baseline(process)]
    if (unread or outside) and why is None:
        problems.append('timing.json "power_state" has no "processes_reason", but '
                        + (f'{" and ".join(unread)} not read' if unread else
                           f'processes outside the baseline ({", ".join(PROCESS_BASELINE)}, graphics) are on the card: '
                           f'{outside!r}'))
    elif not (unread or outside) and why is not None:
        problems.append(f'timing.json "power_state" "processes_reason" is {why!r}, but both lists were read and hold '
                        f'only the baseline ({", ".join(PROCESS_BASELINE)}, graphics)')
    return problems

def spec_problems(spec, kind):
    """The ways timing.json's "spec" breaks its schema (the runner contract above): an object of shader names to
    objects of decimal ids to numbers or booleans, empty for a kind other than kernel, whose runs create no
    pipeline."""
    if not isinstance(spec, dict):
        return [f'timing.json "spec" is {spec!r}, not an object']
    if kind != "kernel" and spec:
        return [f'timing.json "spec" is {spec!r}: a {kind} run creates no pipeline, so it is {{}}']
    problems = []
    for shader, values in spec.items():
        if not NAME.fullmatch(shader):
            problems.append(f'timing.json "spec": {shader!r} is not a shader name (letters, digits and _)')
        if not isinstance(values, dict):
            problems.append(f'timing.json "spec": the value of shader {shader!r} is {values!r}, not an object of ids')
            continue
        for key, value in values.items():
            if not (SPEC_ID.fullmatch(key) and int(key) < 2**32):
                problems.append(f'timing.json "spec": shader {shader!r} has the id {key!r}, not a decimal '
                                "specialization constant id")
            if not (isinstance(value, bool) or _is_number(value)):
                problems.append(f'timing.json "spec": shader {shader!r} id {key!r} is {value!r}, not a number, true or '
                                "false")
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


def judged_precision(backend, row, description, output):
    """The precision of the tolerance key an output of a listed variant (row) is judged under: the list's for a
    backend outside DESCRIBED_BACKENDS; for bk_tt, the one of the output's registered format (tolerances.tt_precision,
    decided by the repository owner), from the variant's `describe` entry (description, ((key, value), ...)) and its
    op's interface (ref/bf16_case.py, tensor_formats, op_interface). Bf16CaseError, KeyError when there is none."""
    if backend not in DESCRIBED_BACKENDS:
        return row.precision
    return tolerances.tt_precision(tensor_formats(dict(description), op_interface(row.op))[output])


@dataclass
class Record:
    """What the summary sections (SUMMARY_SECTIONS) report: the parameters that stand for something missing (id,
    reason, skipped), the error of every passthrough_bf16 output (id, output, CompareResult against the original
    fp32 file), how far the recomputed fp64 reference of every kernel output judged against a derived case moved from
    the original one (id, output, the derived case's directory, max |recomputed - original|), the dump check's notes,
    and what the candidate tests found the tolerance overrides to admit."""

    missing: list = field(default_factory=list)
    deselected_for_missing: int = 0  # the tests one_stand_in_per_module left out for a missing runner
    deselected_backends: set = field(default_factory=set)  # the backends of the tests a selection left out
    unselected_missing: list = field(default_factory=list)  # backends with a missing runner and no test selected
    collected_stand_ins: int = 0  # the collected tests that stand for a missing runner or missing cases
    bf16: list = field(default_factory=list)
    bf16_inputs: list = field(default_factory=list)  # kernels judged against a derived case (_bf16_inputs_section)
    margins: list = field(default_factory=list)  # every kernel output judged: how close to its tolerance (_margin)
    # {(op, variant): (determinism, ((tensor, device format), ...))}: every bk_tt kernel whose outputs were judged
    # (_tt_uncaught_section)
    tt_kernels: dict = field(default_factory=dict)
    dump_notes: list = field(default_factory=list)
    admissions: list = field(default_factory=list)  # [Admission], from the fixture override_report
    candidates_ran: bool = False  # override_report was set up: the candidate tests ran in this session
    last_run: Completed | None = None  # the run Harness.check made last (for the harness's own tests)


def _open_up(directory):
    """Give the owner every permission on directory and on each directory below it (not following links)."""
    os.chmod(directory, stat.S_IRWXU)
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                _open_up(entry.path)


def _remove_tree(directory):
    """shutil.rmtree(directory); if a permission stops it (a directory left without write or search permission),
    open the tree up (_open_up) and remove it again."""
    try:
        shutil.rmtree(directory)
    except PermissionError:
        _open_up(directory)
        shutil.rmtree(directory)


@dataclass(frozen=True)
class Harness:
    """Runs and judges one parameter (check). derived_cases: the session's derived cases (ref/bf16_case.py,
    DerivedCases) under <out_dir>/DERIVED_CASES_DIRECTORY, which the fixture harness and isolated() give it."""

    out_dir: Path
    warmup: int
    iters: int
    timeout: float
    allow_missing: bool
    record: Record
    kill_grace: float = KILL_GRACE_S
    derived_cases: DerivedCases | None = None

    def isolated(self, out_dir, **changes):
        """A copy with its own out_dir, an empty Record and its own derived cases (for the harness's own tests)."""
        return dataclasses.replace(self, out_dir=Path(out_dir), record=Record(),
                                   derived_cases=DerivedCases(Path(out_dir) / DERIVED_CASES_DIRECTORY), **changes)

    def runner_case(self, backend, command, line, case_dir, description=None):
        """A RunnerCase of backend's runner command, listed as line, on case_dir, with the variant's description
        ({key: value}, as `describe` gives it; None for a backend that has none) (for the harness's own tests)."""
        (row,) = parse_list(line)
        case_dir = Path(case_dir)
        return RunnerCase(f"{backend}/{row.op}/{row.variant}/{case_dir.name}", backend, tuple(command), row,
                          case_dir, description=None if description is None else tuple(description.items()))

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
        derived = self._derived(rc, case)
        formats = self._formats(rc, case)
        out = self.out_dir / rc.backend / rc.row.op / rc.row.variant / case.name
        self._empty(out, case.path)
        run_case = case.path if derived is None else derived.path
        command = [*rc.command, "run", rc.row.op, "--variant", rc.row.variant, "--case", run_case, "--out", out,
                   "--warmup", self.warmup, "--iters", self.iters]
        self._check_empty(out)  # immediately before the runner starts
        try:
            done = run_process(command, self.timeout, self.kill_grace)
        except OSError as error:
            pytest.fail(f"cannot start `{shlex.join(map(str, command))}`: {error}", pytrace=False)
        self.record.last_run = done
        self._judge(rc, case, out, done, derived, formats)

    def _derived(self, rc, case):
        """The derived case (ref/bf16_case.py, Derived) the variant runs on for a backend of DESCRIBED_BACKENDS, made
        from its description (DerivedCases.case_for); None for another backend and where the variant runs on the
        original case (a stub, no Float16_b input). A description that gives no derived case fails the parameter."""
        if rc.backend not in DESCRIBED_BACKENDS:
            return None
        if rc.description is None:
            pytest.fail(f"{rc.row.op} {rc.row.variant}: no `describe` entry for a {rc.backend} variant (step 1)",
                        pytrace=False)
        try:
            return self.derived_cases.case_for(case.path, dict(rc.description))
        except Bf16CaseError as error:
            pytest.fail(f"{case.path}: no case for {rc.backend} {rc.row.op} {rc.row.variant} to run on, from its "
                        f"`describe` entry {dict(rc.description)}: {error}", pytrace=False)

    @staticmethod
    def _formats(rc, case):
        """For a backend of DESCRIBED_BACKENDS, {tensor: device format} of every tensor of the case by the variant's
        `describe` entry (ref/bf16_case.py, tensor_formats), each output's to select its table (judged_precision);
        None for another backend and for a stub. The parameter fails, before the run, when the list's precision is
        not the one those formats give (tolerances.tt_listed_precision: bf16 when any tensor is Float16_b, fp32
        otherwise): a contradiction of the runner's own registration."""
        if rc.backend not in DESCRIBED_BACKENDS or rc.row.kind == "stub":
            return None
        formats = tensor_formats(dict(rc.description), case.manifest)  # _derived has accepted the description
        listed = tolerances.tt_listed_precision(formats)
        if rc.row.precision != listed:
            shown = ", ".join(f"{name} {value}" for name, value in formats.items())
            pytest.fail(f"{rc.row.op} {rc.row.variant}: `list` gives precision {rc.row.precision!r}, but its "
                        f"`describe` entry gives the formats {shown}, for which bk_tt lists {listed!r} (bf16 when any "
                        f"tensor is Float16_b, fp32 otherwise); each output is judged with the table of its own format",
                        pytrace=False)
        return formats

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
        """Make out a new, empty directory (module docstring, step 3), after checking that it neither holds nor
        lies in the case directory: remove whatever is at out (a symbolic link itself, not what it points to; any
        other file; a directory with everything in it), then create it."""
        resolved, case_dir = out.resolve(), case_dir.resolve()
        if resolved == case_dir or case_dir in resolved.parents or resolved in case_dir.parents:
            pytest.fail(f"the output directory {out} overlaps the case directory {case_dir}", pytrace=False)
        try:
            if out.is_symlink() or (out.exists() and not out.is_dir()):
                out.unlink()
            elif out.exists():
                _remove_tree(out)
            out.mkdir(parents=True)
        except OSError as error:
            pytest.fail(f"the output directory {out} cannot be emptied before the run: {error}", pytrace=False)

    @staticmethod
    def _check_empty(out):
        """Fail unless out is an empty directory of its own (not a symbolic link)."""
        if out.is_symlink() or not out.is_dir():
            pytest.fail(f"the output directory {out} is not a directory of its own before the run", pytrace=False)
        left = sorted(path.name for path in out.iterdir())
        if left:
            pytest.fail(f"the output directory {out} is not empty before the run: {left}", pytrace=False)

    def _judge(self, rc, case, out, done, derived=None, formats=None):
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
                fail(f"exit 2 without the sentinel {sentinel!r} as the last line of stderr (only the sentinel "
                     f"says not implemented; a usage error is exit 1, and an argument parser's own exit 2 fails)")
            if kind not in NOT_IMPLEMENTABLE_KINDS:
                fail(f"exit 2, not implemented, from kind {kind}: the skeleton implements it for every op")
            if timing.exists():
                fail(f"exit 2, not implemented, but {TIMING_FILE} was written (it marks a complete run)")
            pytest.xfail(sentinel)
        if done.returncode != 0:
            fail("the run failed" + (f" ({TIMING_FILE} was written)" if timing.exists() else ""))
        if kind == "stub":
            fail(f"exit 0 from kind stub: a stub exits 2 with {sentinel!r} as the last line of stderr")

        problems = self._file_problems(rc, case, out)
        if timing.is_file():
            problems += timing_problems(timing.read_text(encoding="utf-8", errors="replace"), rc, case.name,
                                        self.warmup, self.iters)
        problems += self._output_problems(rc, case, out, derived, formats)
        if problems:
            fail("\n".join(problems))

    @staticmethod
    def _envelope(rc):
        """Whether the run writes envelope files: a kernel listed nondet."""
        return rc.row.kind == "kernel" and rc.row.determinism == "nondet"

    def _file_problems(self, rc, case, out):
        wanted = {f"{name}.npy" for name in case.outputs} | {TIMING_FILE}
        if self._envelope(rc):
            wanted |= {f"{name}.{key}.npy" for name in case.outputs for key in ENVELOPES}
        present = {path.name for path in out.iterdir()}
        missing = sorted(wanted - present)
        extra = sorted(present - wanted - set(OUTPUT_DIRECTORIES.get(rc.backend, ())))
        not_files = sorted(name for name in wanted & present if not (out / name).is_file())
        problems = [f"missing {name} in {out}" for name in missing]
        problems += [f"{name} is not a regular file, in {out}" for name in not_files]
        problems += [f"unexpected {name} in {out} (a run writes <output>.npy per expected output and "
                     f"{TIMING_FILE}, and a kernel listed nondet <output>.min.npy and <output>.max.npy per output)"
                     for name in extra]
        if not (missing or not_files):
            # The strict order (timing.json written after every output) is not observable here: see the module
            # docstring. A timing.json older than an output was certainly written before it.
            written = (out / TIMING_FILE).stat().st_mtime_ns
            older = [name for name in sorted(wanted - {TIMING_FILE}) if (out / name).stat().st_mtime_ns > written]
            problems += [f"{TIMING_FILE} is older than {name}: it must be written last, as it marks a complete run"
                         for name in older]
        return problems

    def _output_problems(self, rc, case, out, derived=None, formats=None):
        """Each output's file judged by its kind; for a kernel listed nondet also its two envelope files, by the same
        Tol (the module docstring: the envelope of every launch is within an interval exactly when every launch is),
        each problem naming its file. With a derived case (Harness._derived) the expected outputs are the derived
        case's: the reference recomputed from the rounded inputs (mode kernel) or the rounded fp32 files (mode
        passthrough_bf16); a kernel's outputs are recorded for the summary section of bfloat16 inputs. formats
        (Harness._formats): each output judged with the table of its own format; a bk_tt kernel judged is recorded
        for the summary section of what its limits do not catch."""
        judged = case if derived is None else case_files.DumpedCase(case.op, case.name, derived.path)
        files = [(name, f"{name}.npy", name) for name in case.outputs]
        if self._envelope(rc):
            files += [(name, f"{name}.{key}.npy", f"{name}.{key}.npy ({what})") for name in case.outputs
                      for key, what in ENVELOPES.items()]
        problems = []
        for name, file, label in files:
            path = out / file
            if not path.is_file():
                continue  # reported by _file_problems
            try:
                actual = np.load(path, allow_pickle=False)
            except (OSError, ValueError) as error:
                problems.append(f"{file} cannot be read: {error}")
                continue
            try:
                refs = case_files.refs(judged, name)
                original = refs if derived is None else case_files.refs(case, name)
            except (OSError, ValueError) as error:
                problems.append(f"{name}: the expected output cannot be read: {error}")
                continue
            problems += [f"{label}: {problem}" for problem in self._judge_output(rc, name, actual, refs, original,
                                                                                derived, formats)]
            if derived is not None and rc.row.kind == "kernel" and file == f"{name}.npy":
                self.record.bf16_inputs.append((rc.id, name, derived.path, derived.fp64_shift.get(name)))
        if formats is not None and rc.row.kind == "kernel":
            self.record.tt_kernels.setdefault((rc.row.op, rc.row.variant), (rc.row.determinism, tuple(formats.items())))
        return problems

    def _judge_output(self, rc, name, actual, refs, original=None, derived=None, formats=None):
        """The problems of one output file by its kind, against refs (the derived case's where there is one; original:
        the original case's, for passthrough_bf16's reported error), under the tolerance key of the output
        (judged_precision: the list's precision, or for bk_tt the output's registered format's)."""
        kind, row = rc.row.kind, rc.row
        precision = row.precision if formats is None else tolerances.tt_precision(formats[name])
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
                tol = lookup(rc.backend, precision, row.determinism, row.op, name)
            except KeyError as error:
                problems.append(f"no tolerance for the zeros check: {error.args[0]}")
            else:
                result = compare(actual, refs, tol)
                if result.reason != "tolerance":
                    problems.append(f"compare() must fail the zeros output as 'tolerance' under the runner's own key "
                                    f"({rc.backend}, {precision}, {row.determinism}), {tol}: {_result(result)}"
                                    + (" (this case cannot catch a kernel that writes zeros)" if result.ok else ""))
            result = compare(actual, refs, EXACT)
            if result.reason != "bitwise":
                problems.append(f"compare() must fail the zeros output as 'bitwise' under EXACT: {_result(result)}")
            return problems
        if kind == "passthrough_bf16":
            if not np.isfinite(actual).all():
                return [f"{np.count_nonzero(~np.isfinite(actual))} elements are NaN or Inf"]
            self.record.bf16.append((rc.id, name, compare(actual, refs if original is None else original, EXACT)))
            if derived is None:
                return []
            result = compare(actual, refs, EXACT)
            if result.ok:
                return []
            return [f"not the derived case's fp32 file (rounded to bfloat16, {derived.path}) bit for bit: "
                    f"{_result(result)}"]
        # kernel: the variant's override where it has one (tests/tolerances.py, OVERRIDES), else the table's entry
        try:
            tol = lookup(rc.backend, precision, row.determinism, row.op, name, variant=row.variant)
            default = lookup(rc.backend, precision, row.determinism, row.op, name)
        except KeyError as error:
            return [f"no tolerance: {error.args[0]}"]
        result = compare(actual, refs, tol)
        self.record.margins.append((rc.id, name, *_margin(actual, refs, tol, result), result))
        if result.ok:
            return []
        key = "" if formats is None else (f" (output {name} registered {formats[name]}: key ({rc.backend}, "
                                          f"{precision}, {row.determinism}))")
        override = f" (the override of variant {row.variant}, in place of {default})" if tol != default else ""
        against = "" if derived is None else (f" against the reference recomputed from the inputs rounded to bfloat16 "
                                              f"({derived.path})")
        return [f"compare() under {tol}{key}{override}{against}: {_result(result)}"]


@pytest.fixture(scope="session")
def conftest_module():
    """This module, for the harness's own tests of its functions (tests/test_runner_case.py)."""
    return sys.modules[__name__]


@pytest.fixture(scope="session")
def harness(request):
    options = request.config.stash[OPTIONS]
    return Harness(options.out_dir, options.warmup, options.iters, options.timeout, options.allow_missing,
                   request.config.stash[RECORD], derived_cases=DerivedCases(options.out_dir / DERIVED_CASES_DIRECTORY))


@dataclass(frozen=True)
class Admission:
    """A wrong computation that an override's bound accepts (OverrideReport.admits)."""

    key: tuple[str, str, str]
    op: str
    variant: str
    output: str
    computation: str
    case: str
    ratio: float


class OverrideReport:
    """What the fixture override_report records for the summary section "tolerance overrides": each wrong
    computation that an override's bound accepts, as the candidate tests (tests/test_tolerances.py) find them. An
    override exists for a correct but less accurate algorithm that the table's entry rejects, so its bound may
    accept a wrong computation too; that is shown, not failed. Setting the fixture up marks the Record: the
    candidate tests ran in this session."""

    def __init__(self, record):
        self.record = record
        record.candidates_ran = True

    def admits(self, key, op, variant, output, computation, case, ratio):
        """Record that the override of (key, op, variant, output) accepts the wrong computation on case; ratio is
        the candidate test's measure of it against the override's bound."""
        self.record.admissions.append(Admission(tuple(key), op, variant, output, computation, case, ratio))


@pytest.fixture(scope="session")
def override_report(request):
    """The session's OverrideReport (for the candidate tests of tests/test_tolerances.py)."""
    return OverrideReport(request.config.stash[RECORD])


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


def _missing_section(reporter, config, record):
    collect_only = config.getoption("collectonly")
    if not (record.missing or record.deselected_for_missing or record.unselected_missing
            or (collect_only and record.collected_stand_ins)):
        return
    reporter.section("missing runners and cases")
    if collect_only and record.collected_stand_ins:  # nothing ran: count what was collected, not what failed
        tests = _plural(record.collected_stand_ins, "collected test")
        reporter.write_line(f"--collect-only: no test ran; {tests} would stand for a missing runner or missing cases")
    elif collect_only:
        reporter.write_line("--collect-only: no test ran, and no collected test stands for a missing runner or "
                            "missing cases")
    elif record.missing:
        skipped = sum(1 for _, _, skip in record.missing if skip)
        failed = len(record.missing) - skipped
        tests = "1 test stands" if len(record.missing) == 1 else f"{len(record.missing)} tests stand"
        reporter.write_line(f"{tests} for a missing runner or missing cases: {skipped} skipped "
                            f"(--allow-missing-backend), {failed} failed")
    if record.deselected_for_missing:
        reporter.write_line(f"{_plural(record.deselected_for_missing, 'more test')} of a missing runner "
                            f"deselected: one test per module and runner stands for it")
    for backend in record.unselected_missing:
        path = runner_path(backend, config.stash[OPTIONS])
        none = f"none was collected for {backend}" if collect_only else f"nothing ran for {backend}"
        reporter.write_line(f"{backend}: runner {path} is missing, and the selection (-k, -m or --deselect) left none "
                            f"of its tests: {none} (a statement, not a failure)")
    by_problem = {}
    for id, problem, skip in record.missing:
        by_problem.setdefault(problem, []).append(f"{'SKIPPED' if skip else 'FAILED'} {id}")
    for problem, tests in by_problem.items():
        reporter.write_line(f"  {problem}:")
        for test in tests:
            reporter.write_line(f"    {test}")
    if any(CPU_ONLY_COMMAND in problem for problem in by_problem):  # a hardware backend's missing runner
        reporter.write_line(f"Without a GPU or the Tenstorrent card, run the CPU-only checks: `{CPU_ONLY_COMMAND}` "
                            f"(the NumPy fake runner; README, \"CPU-only checks\").")


def _bf16_section(reporter, config, record):
    if not record.bf16:
        return
    reporter.section("passthrough_bf16 error (against the fp32 expected output; reported, not judged)")
    reporter.write_line(f"{'test':<60} {'output':<8} {'max_abs':>10} {'max_rel':>10} {'differ':>16}")
    for id, name, result in record.bf16:
        reporter.write_line(f"{id:<60} {name:<8} {result.max_abs:>10.3g} {result.max_rel:>10.3g} "
                            f"{f'{result.n_over}/{result.n_total}':>16}")


def _bf16_inputs_section(reporter, config, record):
    if not record.bf16_inputs:
        return
    reporter.section("bfloat16 inputs: how far rounding them moved the fp64 reference (information, not judged)")
    reporter.write_line("Each kernel output below ran on a derived case (ref/bf16_case.py: its Float16_b inputs "
                        "rounded to bfloat16) and was judged against the reference recomputed from those inputs.")
    reporter.write_line(f"{'test':<60} {'output':<8} {'max |recomputed fp64 - original fp64|':>40}")
    for id, name, _, shift in record.bf16_inputs:
        reporter.write_line(f"{id:<60} {name:<8} {shift:>40.3g}")


def _margin(actual, refs, tol, result):
    """(|a - e|, the tolerance's limit there, their ratio) at compare()'s worst element, the one of the largest
    |a - e| / limit (tests/compare.py; a ratio above 1 fails); NaNs when nothing was compared (a wrong shape or dtype)
    or the element is not finite."""
    nan = float("nan")
    if not result.worst_index or not (math.isfinite(result.worst_actual) and math.isfinite(result.worst_expected)):
        return nan, nan, nan
    expected = (refs.fp32 if tol.ref == "fp32" else refs.fp64).astype(np.float64)
    limit = float(tol.bound(expected, refs)[result.worst_index])
    diff = abs(float(result.worst_actual) - float(result.worst_expected))
    return diff, limit, (diff / limit if limit > 0 else (math.inf if diff > 0 else 0.0))


def _margins_section(reporter, config, record):
    if not record.margins:
        return
    reporter.section("kernel outputs: how close each came to its tolerance (information; a ratio above 1 fails)")
    reporter.write_line(f"{'test':<60} {'output':<8} {'|a - e|':>10} {'limit':>10} {'ratio':>8} {'over':>14}  worst at")
    for id, name, diff, limit, ratio, result in record.margins:
        reporter.write_line(f"{id:<60} {name:<8} {diff:>10.3g} {limit:>10.3g} {ratio:>8.3g} "
                            f"{f'{result.n_over}/{result.n_total}':>14}  {result.worst_index}")


def _tt_uncaught_section(reporter, config, record):
    """Every bk_tt kernel whose outputs this session judged, with its registered formats and each output's key, and
    the must-fail computations of tests/fp32_candidates.py its limits do not catch, in the model of those formats
    (fp32_candidates.registered_uncaught: its Float16_b inputs rounded, the reference recomputed from them, its
    Float16_b outputs rounded once, each output judged with the table of its own format, its overrides included), at
    the seeds and batch sizes of the pinned measurements; computed once per (op, formats, limits), when the summary
    is printed, and "uncaught: none" when every instance of every one is caught. Imported here: only a session that
    judged a bk_tt kernel needs that module."""
    if not record.tt_kernels:
        return
    from tests import fp32_candidates

    seeds = ", ".join(map(str, fp32_candidates.RULE_SEEDS))
    batches = " and ".join(map(str, fp32_candidates.RULE_BATCHES))
    reporter.section("tt kernels: the must-fail computations their registered formats' limits do not catch "
                     "(information, not judged)")
    reporter.write_line(f"tests/fp32_candidates.py's computations tagged must fail, at seeds {seeds} and B = "
                        f"{batches} (the pinned measurements' cases), in the model of each variant's formats: its "
                        f"Float16_b inputs rounded, the reference recomputed from them, its Float16_b outputs rounded "
                        f"once, each output judged with the table of its own format.")
    computed = {}
    for (op, variant), (determinism, formats) in record.tt_kernels.items():
        formats = dict(formats)
        outputs = list(op_interface(op)["expected"])
        keys = ", ".join(f"{name} tt/{tolerances.tt_precision(formats[name])}/{determinism}" for name in outputs)
        reporter.write_line(f"{op} {variant}: " + ", ".join(f"{name} {value}" for name, value in formats.items())
                            + f"; judged {keys}")
        try:
            tables = fp32_candidates.format_tables(op, formats, variant, determinism)
            cached = (op, tuple(formats.items()), determinism, tuple(sorted(tables.items(), key=lambda item: item[0])))
            if cached not in computed:
                computed[cached] = fp32_candidates.registered_uncaught(op, formats, variant, determinism)
            rows = computed[cached]
        except Exception as error:  # information only: a problem here must not hide the rest of the summary
            reporter.write_line(f"    uncaught: not evaluated ({type(error).__name__}: {error})")
            continue
        for row in rows:
            reporter.write_line(f"    uncaught (must fail): {row.computation} on {row.label} ({row.output}, "
                                f"{row.device_format}, {'/'.join(row.key)}, ratio {row.ratio:.3g}, {row.missed} of "
                                f"{row.instances} instances)")
        if not rows:
            reporter.write_line("    uncaught: none (every must-fail computation is caught in every instance)")


def _dump_notes_section(reporter, config, record):
    if not record.dump_notes:
        return
    reporter.section("dump check notes (ref.dump --check: information, not violations)")
    for note in record.dump_notes:
        reporter.write_line(note)


def _bound(tol):
    """A Tol as the overrides section prints it: its bound's repr (isclose(rtol=..., atol=...)) and its file."""
    if tol is None:
        return "no table entry"
    return f"{'bitwise' if tol.bound is None else repr(tol.bound)} against {tol.ref}"


def _override_use(config, entry):
    """Whether a runner of this session lists the variant an override (tolerances.OverrideInForce) is for, as a
    kernel under the override's key."""
    options = config.stash.get(OPTIONS, None)
    if options is None or entry.backend not in options.backends:
        return "backend not requested"
    discovered = config.stash.get(DISCOVERY, None)
    if discovered is None:
        return "not known: no runner was listed in this session (no runner test was collected)"
    found = discovered[entry.backend]
    if found.problem is not None:
        state = "missing" if found.missing else f"not listed (its {found.stage} failed)"
        return f"not used by any listed variant: the {entry.backend} runner is {state}"
    rows = [row for row in found.rows if (row.op, row.variant) == (entry.op, entry.variant)]

    def key_of(row):
        """The key the override's output of row is judged under (judged_precision), or None."""
        try:
            description = None if found.described is None else found.described[(row.op, row.variant)]
            return (entry.backend, judged_precision(entry.backend, row, description, entry.output), row.determinism)
        except (Bf16CaseError, KeyError):
            return None

    if any(row.kind == "kernel" and key_of(row) == entry.key for row in rows):
        return f"used: the {entry.backend} runner lists {entry.op} {entry.variant}, a kernel under this key"
    listed = ", ".join(f"{row.kind} {row.precision} {row.determinism}" for row in rows)
    return "not used by any listed variant" + (f" ({entry.op} {entry.variant} is listed as {listed})" if rows else "")


ADMISSION_ROLES = ("must fail under the table", "not detectable under the table",
                   "a correct computation the table rejects")  # in the order the summary lists admissions


def _admission_role(admission):
    """What the admitted computation is under the table's entry: one of ADMISSION_ROLES, from its candidate in
    tests/fp32_candidates.py (CANDIDATES[op]: a wrong one must fail on the case's label, or is not detectable
    there; "correct, other" is correct), else that it is none of them. Imported here: only a summary with an
    admission needs that module."""
    from tests import fp32_candidates

    found = [candidate for candidate in fp32_candidates.CANDIDATES.get(admission.op, ())
             if candidate.name == admission.computation]
    if not found:
        return f"not a computation of tests/fp32_candidates.py for {admission.op}"
    (candidate,) = found
    if candidate.role == "wrong":
        return ADMISSION_ROLES[0 if candidate.must_fail(fp32_candidates.label_of(admission.case)) else 1]
    return ADMISSION_ROLES[2] if candidate.role == "correct, other" else f"role {candidate.role!r}"


def _overrides_section(reporter, config, record):
    """Every override of tests/tolerances.py in force, whether this session's runners list its variant, and what
    the candidate tests found it to admit (OverrideReport), each admission marked with what the computation is
    under the table's entry, the must-fail ones first."""
    entries = tolerances.overrides()
    if not entries:
        return
    reporter.section("tolerance overrides (tests/tolerances.py, OVERRIDES: in force in this session)")
    for entry in entries:
        reporter.write_line(f"({', '.join(entry.key)}) {entry.op} variant {entry.variant}, output {entry.output}: "
                            f"{_bound(entry.override)} in place of {_bound(entry.default)}")
        reporter.write_line(f"    reason: {entry.reason}")
        reporter.write_line(f"    listed: {_override_use(config, entry)}")
        admitted = [(_admission_role(admission), admission) for admission in record.admissions
                    if (admission.key, admission.op, admission.variant, admission.output)
                    == (entry.key, entry.op, entry.variant, entry.output)]
        order = {role: rank for rank, role in enumerate(ADMISSION_ROLES)}
        for role, admission in sorted(admitted, key=lambda pair: order.get(pair[0], len(order))):
            reporter.write_line(f"    admits ({role}): {admission.computation} on {admission.case} "
                                f"({admission.output}, ratio {admission.ratio:.3g})")
        if not admitted:
            reporter.write_line("    admits: " + ("no wrong computation recorded by the candidate tests that ran in "
                                                  "this session" if record.candidates_ran
                                                  else "not evaluated in this session (no candidate test ran)"))


# The summary's sections, in this order: each prints nothing when it has nothing to report.
SUMMARY_SECTIONS = (_missing_section, _bf16_section, _bf16_inputs_section, _margins_section, _tt_uncaught_section,
                    _dump_notes_section, _overrides_section)


def pytest_terminal_summary(terminalreporter, config):
    record = config.stash.get(RECORD, None)
    if record is None:
        return
    for section in SUMMARY_SECTIONS:
        section(terminalreporter, config, record)
