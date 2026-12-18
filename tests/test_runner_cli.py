"""The runner command line where no case is read and no device is needed, for every requested runner (CONTEXT §7 and
tests/conftest.py's runner contract): a stub exits 2 with the sentinel, a usage error or an (op, variant) that is not
registered exits 1, and none of them reads a case, writes into --out or uses a device.

Each test takes one requested backend through the fixture listed (tests/conftest.py: the runner and its `list`,
after the session's device check). A missing runner fails the first of them (a skip with --allow-missing-backend),
which stands for it, and the others are deselected (tests/conftest.py, one_stand_in_per_module). The runs are given
a case directory that does not exist and an output directory under tmp_path; a stub or an error must leave both as
they were.

The usage errors are the contract's, the same for every runner; where runners differ by design the table says so:
--measure by bk_cuda and bk_vk only, --spec and --selftest drop-barrier by bk_vk only, and --selftest by the C++
runners only (the fake runner has no iteration path for it to check). `describe` is a command of bk_tt only
(DESCRIBE_BACKENDS): for the other runners it is an unknown command, exit 1; its usage errors exit 1 everywhere.

No device: test_list_stubs_and_errors_use_no_device runs `list`, a stub, three usage and registry errors, three
`describe` runs (of every variant, of a stub, of an unregistered pair: exit 0, 0, 1 for bk_tt, 1 for the others) and
three cases that fail their checks (no manifest, a manifest that is not JSON, an input that is not an .npy file) twice,
the second time with no CUDA device visible (CUDA_VISIBLE_DEVICES empty) and the dynamic loader's log on
(LD_DEBUG=libs, written to files): the results are the same, and no NVIDIA driver library is loaded (libcuda;
libnvidia-*; libGLX_nvidia, the NVIDIA Vulkan driver), so neither CUDA nor Vulkan reached the GPU. A Tenstorrent
device opened through a library the runner already links is not seen by this check. Its mirror,
test_the_direct_kinds_use_the_device, runs passthrough and zeros on a real case (tests/test_fake_runner.py's copy of
cases/op02_softmax_ce/model_b100): a hardware runner must use its device for them. `info` of bk_cuda and bk_vk uses
the device as well (test_info_gives_the_cards_state: the card's pstate and maximum clocks).
"""

import json
import os
import re
import subprocess

import pytest

from ref.bf16_case import parse_described
from ref.case_spec import BACKENDS as CPP_BACKENDS
from tests.test_fake_runner import SOFTMAX, copy_case

TIMEOUT = 60  # seconds; a run here takes well under one
SENTINEL = "BK_NOT_IMPLEMENTED op={op} variant={variant}"
SPEC_BACKENDS = ("vk",)  # accept --spec <id>=<value>
MEASURE_BACKENDS = ("cuda", "vk")  # accept --measure, measurement mode (common/include/bk/driver.h)
DROP_BARRIER_BACKENDS = ("vk",)  # accept --selftest drop-barrier
SELFTEST_BACKENDS = CPP_BACKENDS  # accept --selftest
DESCRIBE_BACKENDS = ("tt",)  # have the describe command (tests/conftest.py, DESCRIBED_BACKENDS)
UNREGISTERED_OP = "op99_none"
UNREGISTERED_VARIANT = "not_registered"
DRIVER_LIBRARY = re.compile(r"libcuda\.so|libnvidia-|libGLX_nvidia\.so")

RUN = ["run", "{op}", "--variant", "stub", "--case", "{case}", "--out", "{out}"]  # {op}: an op the runner lists as stub

USAGE_ERRORS = {
    "no-command": [],
    "unknown-command": ["walk"],
    "list-argument": ["list", "extra"],
    "info-argument": ["info", "extra"],
    "missing-op": ["run", "--variant", "stub", "--case", "{case}", "--out", "{out}"],
    "missing-variant": ["run", "{op}", "--case", "{case}", "--out", "{out}"],
    "missing-case": ["run", "{op}", "--variant", "stub", "--out", "{out}"],
    "missing-out": ["run", "{op}", "--variant", "stub", "--case", "{case}"],
    "empty-op": ["run", "", "--variant", "stub", "--case", "{case}", "--out", "{out}"],
    "empty-variant": ["run", "{op}", "--variant", "", "--case", "{case}", "--out", "{out}"],
    "empty-case": ["run", "{op}", "--variant", "stub", "--case", "", "--out", "{out}"],
    "empty-out": ["run", "{op}", "--variant", "stub", "--case", "{case}", "--out", ""],  # the current directory
    "two-ops": [*RUN, "{op}"],
    "option-without-value": ["run", "{op}", "--variant", "--case", "{case}", "--out", "{out}"],
    "unknown-option": [*RUN, "--bogus", "1"],
    "abbreviated-option": ["run", "{op}", "--var", "stub", "--case", "{case}", "--out", "{out}"],
    "iters-0": [*RUN, "--iters", "0"],
    "iters-not-int": [*RUN, "--iters", "1.5"],
    "warmup-negative": [*RUN, "--warmup", "-1"],
    "selftest-unknown": [*RUN, "--selftest", "bogus"],
    "unregistered-op": ["run", UNREGISTERED_OP, "--variant", "passthrough", "--case", "{case}", "--out", "{out}"],
    "unregistered-op-stub": ["run", UNREGISTERED_OP, "--variant", "stub", "--case", "{case}", "--out", "{out}"],
    "unregistered-variant": ["run", "{op}", "--variant", UNREGISTERED_VARIANT, "--case", "{case}", "--out", "{out}"],
    # describe: an unknown command but for bk_tt, whose describe takes nothing or <op> --variant <v>
    "describe-op-without-variant": ["describe", "{op}"],
    "describe-variant-without-op": ["describe", "--variant", "stub"],
    "describe-two-ops": ["describe", "{op}", "{op}", "--variant", "stub"],
    "describe-variant-twice": ["describe", "{op}", "--variant", "stub", "--variant", "stub"],
    "describe-empty-variant": ["describe", "{op}", "--variant", ""],
    "describe-option-of-run": ["describe", "{op}", "--variant", "stub", "--case", "{case}"],
    "describe-unregistered": ["describe", UNREGISTERED_OP, "--variant", "stub"],
}

# Options that only some runners accept: an error for every other runner, even with a stub.
OTHER_RUNNERS_OPTIONS = {
    "spec": (["--spec", "0=64"], SPEC_BACKENDS),
    "measure": (["--measure"], MEASURE_BACKENDS),
    "selftest-drop-barrier": (["--selftest", "drop-barrier"], DROP_BARRIER_BACKENDS),
}

# Runs that must not touch a device, and their exit codes: a case that fails its checks is refused before the
# device is opened, whether its manifest is missing or not JSON, or an input file is not an .npy file.
DEVICE_FREE_RUNS = {
    "list": (["list"], 0),
    "stub": (RUN, 2),
    "unregistered": (USAGE_ERRORS["unregistered-variant"], 1),
    "missing-out": (USAGE_ERRORS["missing-out"], 1),
    "iters-0": (USAGE_ERRORS["iters-0"], 1),
    "manifest-missing": (["run", "{op}", "--variant", "passthrough", "--case", "{case}", "--out", "{out}"], 1),
    "manifest-not-json": (["run", "{op}", "--variant", "passthrough", "--case", "{bad_manifest}", "--out", "{out}"], 1),
    "input-not-npy": (["run", "{op}", "--variant", "zeros", "--case", "{bad_input}", "--out", "{out}"], 1),
}

# The describe runs of a runner that has the command, and their exit codes; for any other runner each exits 1.
DESCRIBE_RUNS = {
    "describe": (["describe"], 0),
    "describe-stub": (["describe", "{op}", "--variant", "stub"], 0),
    "describe-unregistered": (USAGE_ERRORS["describe-unregistered"], 1),
}


def device_free_runs(found):
    """DEVICE_FREE_RUNS and DESCRIBE_RUNS, the latter with exit 1 for a runner without describe."""
    describe = {name: (args, code if found.backend in DESCRIBE_BACKENDS else 1)
                for name, (args, code) in DESCRIBE_RUNS.items()}
    return {**DEVICE_FREE_RUNS, **describe}


def stub_op(found):
    """The first op the runner lists with a stub."""
    ops = sorted(row.op for row in found.rows if row.kind == "stub")
    if not ops:
        pytest.skip(f"{found.runner} lists no stub")
    return ops[0]


def program(found):
    return "fake_runner" if found.backend not in CPP_BACKENDS else f"bk_{found.backend}"


def run(found, tmp_path, args, env=None):
    """The runner with args, {op}, {case} and {out} filled in: a stub op, a case directory that does not exist, and
    tmp_path/out; {bad_manifest} and {bad_input} are the case directories of bad_cases()."""
    fill = {"{op}": stub_op(found), "{case}": str(tmp_path / "no-case"), "{out}": str(tmp_path / "out"),
            "{bad_manifest}": str(tmp_path / "bad-manifest"), "{bad_input}": str(tmp_path / "bad-input")}

    def filled(arg):  # also inside an argument, as in --out={out}
        for placeholder, value in fill.items():
            arg = arg.replace(placeholder, value)
        assert "{" not in arg, f"placeholder left in {arg!r}"
        return arg

    return subprocess.run([*found.command, *map(filled, args)], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=TIMEOUT, env=env)


def describe(done):
    return f"{' '.join(done.args)}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"


def assert_unchanged(tmp_path, before):
    """tmp_path/out holds what it held before the run ({name: bytes}), or does not exist (before None)."""
    out = tmp_path / "out"
    if before is None:
        assert not out.exists()
    else:
        assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def assert_error(found, tmp_path, done, before=None):
    """Exit 1, the reason as the last line of stderr after the runner's name, no sentinel, nothing on stdout, and the
    output directory unchanged."""
    assert done.returncode == 1, describe(done)
    lines = done.stderr.splitlines()
    assert lines and lines[-1].startswith(f"{program(found)}: error: "), describe(done)
    assert "BK_NOT_IMPLEMENTED" not in done.stderr and "Traceback" not in done.stderr, describe(done)
    assert done.stdout == "", describe(done)
    assert_unchanged(tmp_path, before)


def assert_stub(found, tmp_path, done, before):
    """Exit 2 with this run's sentinel as the last line of stderr, nothing on stdout, and the output directory
    unchanged."""
    assert done.returncode == 2, describe(done)
    sentinel = SENTINEL.format(op=stub_op(found), variant="stub")
    assert done.stderr.splitlines()[-1:] == [sentinel], describe(done)
    assert done.stdout == "", describe(done)
    assert_unchanged(tmp_path, before)


@pytest.fixture
def earlier_output(tmp_path):
    """tmp_path/out holding a timing.json of an earlier run: {name: bytes}."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "timing.json").write_text("earlier")
    return {"timing.json": b"earlier"}


def test_a_stub_exits_2_with_the_sentinel_and_reads_and_writes_nothing(listed, tmp_path, earlier_output):
    found = listed()
    assert_stub(found, tmp_path, run(found, tmp_path, RUN), earlier_output)


def test_a_stub_creates_no_output_directory(listed, tmp_path):
    found = listed()
    assert not (tmp_path / "out").exists()
    assert_stub(found, tmp_path, run(found, tmp_path, RUN), None)


def test_a_stub_takes_the_options_of_a_run(listed, tmp_path, earlier_output):
    found = listed()
    done = run(found, tmp_path, ["run", "{op}", "--variant=stub", "--case={case}", "--out={out}", "--warmup", "0",
                                 "--iters=1"])
    assert_stub(found, tmp_path, done, earlier_output)


def test_selftest_skip_op_leaves_a_stub_a_stub(listed, tmp_path, earlier_output):
    """--selftest skip-op runs every kind but stub through the iteration path; a stub still exits 2 with the
    sentinel. The fake runner has no --selftest: a usage error."""
    found = listed()
    done = run(found, tmp_path, [*RUN, "--selftest", "skip-op"])
    if found.backend in SELFTEST_BACKENDS:
        assert_stub(found, tmp_path, done, earlier_output)
    else:
        assert_error(found, tmp_path, done, earlier_output)


@pytest.mark.parametrize("args", USAGE_ERRORS.values(), ids=USAGE_ERRORS.keys())
def test_usage_and_registry_errors_exit_1(listed, tmp_path, args):
    found = listed()
    listed_pairs = {(row.op, row.variant) for row in found.rows}
    assert not any(op == UNREGISTERED_OP or variant == UNREGISTERED_VARIANT for op, variant in listed_pairs)
    assert_error(found, tmp_path, run(found, tmp_path, args))


@pytest.mark.parametrize("option", OTHER_RUNNERS_OPTIONS, ids=OTHER_RUNNERS_OPTIONS.keys())
def test_an_option_of_another_runner_exits_1(listed, tmp_path, earlier_output, option):
    """A runner that does not accept the option refuses it as a usage error, also with a stub; the runner that
    accepts it takes it, and a stub stays a stub (exit 2 with the sentinel, nothing read or written)."""
    found = listed()
    args, backends = OTHER_RUNNERS_OPTIONS[option]
    done = run(found, tmp_path, [*RUN, *args])
    if found.backend in backends:
        assert_stub(found, tmp_path, done, earlier_output)
    else:
        assert_error(found, tmp_path, done, earlier_output)


def test_describe_is_a_command_of_bk_tt_alone(listed, tmp_path):
    """bk_tt describes every listed variant ("<op> <variant> <key>: <value>" lines, nothing on stderr) and one variant
    ("<key>: <value>": a stub's is its kind alone), reading and writing nothing; for any other runner `describe` is an
    unknown command, exit 1."""
    found = listed()
    every = run(found, tmp_path, ["describe"])
    one = run(found, tmp_path, ["describe", "{op}", "--variant", "stub"])
    if found.backend not in DESCRIBE_BACKENDS:
        assert_error(found, tmp_path, every)
        assert_error(found, tmp_path, one)
        return
    assert every.returncode == 0 and every.stderr == "", describe(every)
    assert {(row.op, row.variant) for row in found.rows} == set(parse_described(every.stdout))
    assert (one.returncode, one.stdout, one.stderr) == (0, "kind: stub\n", ""), describe(one)
    assert_unchanged(tmp_path, None)


def bad_cases(found, tmp_path):
    """tmp_path/bad-manifest, whose manifest.json is not JSON, and tmp_path/bad-input, whose manifest is valid for
    a stub op but whose input file is not an .npy file."""
    (tmp_path / "bad-manifest").mkdir()
    (tmp_path / "bad-manifest" / "manifest.json").write_text("{")
    (tmp_path / "bad-input").mkdir()
    manifest = {"op": stub_op(found), "case": "bad-input", "seed": 0, "ref_commit": "", "layout": "NCHW",
                "inputs": {"x": {"file": "x.npy", "dtype": "float32", "shape": [2]}},
                "expected": {"y": {"fp64": "y.f64.npy", "fp32": "y.f32.npy", "shape": [2]}}, "params": {}}
    (tmp_path / "bad-input" / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "bad-input" / "x.npy").write_bytes(b"not an npy file")


def test_list_stubs_and_errors_use_no_device(listed, tmp_path):
    found = listed()
    bad_cases(found, tmp_path)
    logs = tmp_path / "ld"
    logs.mkdir()
    without_device = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LD_DEBUG": "libs",
                      "LD_DEBUG_OUTPUT": str(logs / "run")}  # the loader adds .<pid>
    runs = device_free_runs(found)
    for name, (args, code) in runs.items():
        plain = run(found, tmp_path, args)
        assert plain.returncode == code, describe(plain)
        hidden = run(found, tmp_path, args, env=without_device)
        assert (hidden.returncode, hidden.stdout, hidden.stderr) == (plain.returncode, plain.stdout, plain.stderr), (
            f"{name}: differs without a device:\n{describe(plain)}\n{describe(hidden)}")
        assert_unchanged(tmp_path, None)
    texts = [path.read_text(errors="replace") for path in sorted(logs.iterdir())]
    assert len(texts) >= len(runs) and all("calling init:" in text for text in texts), (
        "LD_DEBUG wrote no loader log for every run: the check below would see nothing")
    loaded = sorted({line.strip() for text in texts for line in text.splitlines() if DRIVER_LIBRARY.search(line)})
    assert not loaded, "a driver library was loaded:\n" + "\n".join(loaded[:20])


# How a hardware runner's device is hidden from it, the error it then gives, and the driver library that a run on the
# device loads. A hardware backend without an entry fails test_the_direct_kinds_use_the_device: its stage adds one.
# vk: the Vulkan loader reads only the driver manifests VK_ICD_FILENAMES names (the system's loader 1.3.204 ignores the
# newer name, VK_DRIVER_FILES), and /dev/null names none, so the loader has no driver and no device; the NVIDIA Vulkan
# driver is libGLX_nvidia.
# tt: the user mode driver inside the TT runtime lists the cards TT_VISIBLE_DEVICES names, and an empty value names
# none, so the runner finds no device 0 to open (TT_METAL_VISIBLE_DEVICES, the runtime's own name, is read but not
# used at the pinned commit). No "loads": bk_tt links the TT runtime, so its libraries are loaded by every run, the
# ones that use no device included, and a library load is no evidence of the card's use, which goes through
# /dev/tenstorrent; the test asserts the error of the hidden run and the success of the plain one alone.
DEVICES = {"cuda": {"hide": {"CUDA_VISIBLE_DEVICES": ""}, "says": "cudaErrorNoDevice", "loads": "libcuda.so"},
           "vk": {"hide": {"VK_ICD_FILENAMES": os.devnull}, "says": "no Vulkan device", "loads": "libGLX_nvidia.so"},
           "tt": {"hide": {"TT_VISIBLE_DEVICES": ""}, "says": "cannot open the Tenstorrent device 0"}}


POWER_INFO_KEYS = ("pstate", "max_mem_clock_mhz", "max_core_clock_mhz")  # common/include/bk/power_state.h


def test_info_gives_the_cards_state(listed, tmp_path):
    """`info` of bk_cuda and bk_vk ends with the card's current pstate and maximum memory and SM clocks, read through
    NVML: each key once, a number, and the maxima those nvidia-smi reads for the card (a read-only query; the
    runners print no identifier of the card). The fake runner has no card and prints none of them. Like the direct
    kinds, it uses the device: the runner opens it after the session's device check."""
    found = listed()
    done = run(found, tmp_path, ["info"])
    assert done.returncode == 0, describe(done)
    pairs = [line.split(": ", 1) for line in done.stdout.splitlines()]
    info = {key: value for key, value in pairs if key in POWER_INFO_KEYS}
    if found.backend not in ("cuda", "vk"):
        assert info == {}, info
        return
    assert [key for key, _ in pairs if key in POWER_INFO_KEYS] == list(POWER_INFO_KEYS), done.stdout
    assert all(re.fullmatch(r"\d+", value) for value in info.values()), info
    smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.memory,clocks.max.sm", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert smi.returncode == 0, smi.stderr
    maxima = [line.replace(" ", "").split(",") for line in smi.stdout.splitlines()]
    assert [info["max_mem_clock_mhz"], info["max_core_clock_mhz"]] in maxima, (info, smi.stdout)
    assert 0 <= int(info["pstate"]) <= 15


@pytest.mark.parametrize("variant", ["passthrough", "zeros"])
def test_the_direct_kinds_use_the_device(listed, tmp_path, variant):
    """passthrough and zeros exist to prove the device's buffer path before any kernel does: a runner that wrote
    the same files from host memory would pass every comparison. So a valid run of a hardware runner with its
    device hidden exits 1 with the runner's no-device error and writes neither an output nor timing.json, and the
    same run in the session's environment exits 0 and loads the device's driver library (LD_DEBUG=libs, as in
    test_list_stubs_and_errors_use_no_device; not for bk_tt, which loads its runtime in every run: DEVICES). The fake
    runner has no device: hidden or not, it runs, and it loads no driver library. The device is opened by the runner
    only, after the session's device check."""
    found = listed()
    device = DEVICES.get(found.backend)
    assert device or found.backend not in CPP_BACKENDS, f"DEVICES has no entry for {found.backend}"
    case_dir = copy_case(tmp_path / "cases", *SOFTMAX)
    logs = tmp_path / "ld"
    logs.mkdir()

    def run_on(out, env):
        return subprocess.run([*found.command, "run", SOFTMAX[0], "--variant", variant, "--case", str(case_dir),
                               "--out", str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=TIMEOUT, env={**os.environ, **env})

    hidden = run_on(tmp_path / "hidden-out", device["hide"] if device else {"CUDA_VISIBLE_DEVICES": ""})
    plain = run_on(tmp_path / "out", {"LD_DEBUG": "libs", "LD_DEBUG_OUTPUT": str(logs / "run")})
    assert plain.returncode == 0, describe(plain)
    texts = [path.read_text(errors="replace") for path in logs.iterdir()]
    assert texts and all("calling init:" in text for text in texts), "LD_DEBUG wrote no loader log"
    if device:
        assert hidden.returncode == 1, describe(hidden)
        last = hidden.stderr.splitlines()[-1:]
        assert last and last[0].startswith(f"{program(found)}: error: ") and device["says"] in last[0], describe(hidden)
        assert not (tmp_path / "hidden-out").exists(), sorted(path.name for path in (tmp_path / "hidden-out").iterdir())
        if "loads" in device:  # tt has none (DEVICES)
            assert any(device["loads"] in text for text in texts), f"{device['loads']} was not loaded"
    else:
        assert hidden.returncode == 0, describe(hidden)
        assert not any(DRIVER_LIBRARY.search(text) for text in texts)
