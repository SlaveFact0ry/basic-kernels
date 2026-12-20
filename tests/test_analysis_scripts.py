"""The analysis scripts without a device: scripts/sass_dump.sh and scripts/profile_cuda.sh (their usage errors, a
missing runner, sass_dump.sh's filter by kernel name (a stand-in cuobjdump first on PATH, and the real one on the real
build when both are there), and profile_cuda.sh's output directory, refused or emptied before its device command
(stand-ins of ncu and uv first on PATH: the stand-in uv, which the script starts scripts/with_device.py with, answers as
the wrapper does for a busy card, exit 75, so no device command runs here)); scripts/tt_disasm.sh (a stand-in build
directory, kernel cache and SFPI objdump, and the real ones when the build has compiled op00_saxpy_naive); and
scripts/profile_tt.py (its record's summary from small records made with the real record's header line, and the whole
script in this process with a stand-in bk_tt and a stand-in device check).

- sass_dump.sh: unknown option, two names, an empty name, --build-dir without a directory: exit 2. No runner: exit 1
  naming the build command. A name no kernel has: exit 1 listing the kernels. A name: only the kernels whose name holds
  it, each from its "Function :" line to its line of dots, after one "#" line. No name: every kernel. On the real
  build (skipped with the reason when bk_cuda or cuobjdump is not there, as in CI): op00_saxpy_naive's SASS has LDG
  and STG, and the "Function :" lines are cuobjdump's.
- profile_cuda.sh: too few arguments, an unknown option, a name that is not one, a --clock-control value the script
  does not pass on (it passes none and base; ncu's reset profiles nothing) or none at all: exit 2, nothing started.
  No runner, a case directory without manifest.json: exit 1. An output directory with files and no mark, a symbolic
  link, a file: exit 1, nothing deleted, uv never started. A marked directory: emptied but for its mark, then the
  device command through the wrapper, whose 75 is passed on. ncu's --clock-control: none without the option, the
  value given with it, and the value used printed, with the statement that ncu changes the GPU's clock state for
  base.
- tt_disasm.sh: no kernel, two kernels, an unknown option, a name that is not one: exit 2. No kernel cache, a kernel
  never compiled (the message names scripts/profile_tt.py), a data movement kernel, ELFs without the copies the runtime
  writes when it loads them, no root, no disassembler: exit 1, objdump never started. Otherwise every
  trisc<N>.elf.xip.elf of the kernel, of every build key and kernel hash, in sorted order, each under one "## trisc<N>
  (<role>): <path from the build directory>" line, objdump's file header left out; $TT_METAL_RUNTIME_ROOT before the
  build's BK_TT_METAL_HOME; the root's path never printed, objdump's messages included; ELFs of the kernel in the TT
  runtime's default cache in HOME never shown or disassembled. On the real build (skipped with the reason when it has
  not compiled op00_saxpy_naive, as in CI): three headers per kernel directory, as many as the cache's files, and
  trisc1's code has SFPU instructions.
- profile_tt.py: the record (RECORD_HEADER, the real record's header line) cut into launches of each program, the
  warm-up launches left out of every figure, the per-RISC columns (not the QUASAR ones), each timed launch's sum / 1e6
  against iters_ms by == (the first launch that differs named); a record or a timing.json not as described refused.
  The whole script: the derived case run for Float16_b inputs, the case itself otherwise; two programs told apart; a
  launch not equal: exit 1; the device check before any bk_tt command, a busy device: exit 75, nothing run or made; a
  missing runner or case, an output directory not its own: exit 1 before the device check, nothing deleted; its own
  directory emptied but for its mark; a failed run and a run that timed nothing: exit 1; usage errors: exit 2.
"""

import csv
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests import tt_float32_path

REPOSITORY = Path(__file__).resolve().parents[1]
SASS_DUMP = REPOSITORY / "scripts" / "sass_dump.sh"
PROFILE_CUDA = REPOSITORY / "scripts" / "profile_cuda.sh"
TT_DISASM = REPOSITORY / "scripts" / "tt_disasm.sh"
PROFILE_TT = REPOSITORY / "scripts" / "profile_tt.py"

# cuobjdump -sass of a program with two kernels, in cuobjdump's layout (fat binary headers, then each kernel from its
# "Function :" line to a line of dots).
SASS = """
Fatbin elf code:
================
arch = sm_86

	code for sm_86
		Function : _Z16op00_saxpy_naiveifPKfPf
	.headerflags	@"EF_CUDA_SM86"
        /*0000*/                   LDG.E R2, [R2.64] ;
        /*0010*/                   STG.E [R4.64], R7 ;
		..........

		Function : _Z9other_kerv
	.headerflags	@"EF_CUDA_SM86"
        /*0000*/                   EXIT ;
		..........
"""

STAND_IN = '''#!/bin/sh
echo "{name} $*" >> "$BK_STANDIN_LOG"
{body}
'''


@pytest.fixture
def tools(tmp_path):
    """run(script, *args) -> (completed process, log lines): the script with stand-ins of cuobjdump, ncu and uv first
    on PATH (each logs its call to calls.log) and a stand-in runner at build/bin/bk_cuda (a file; the stand-ins never
    run it)."""
    bin_dir, log = tmp_path / "path", tmp_path / "calls.log"
    bin_dir.mkdir()
    (tmp_path / "sass.txt").write_text(SASS)
    for name, body in (("cuobjdump", f'cat "{tmp_path / "sass.txt"}"'),
                       ("ncu", 'echo "Version 2024.1.1.0 (stand-in)"'),
                       ("uv", 'echo "with_device: cuda: NOT AVAILABLE: busy (stand-in)" >&2; exit 75')):
        (bin_dir / name).write_text(STAND_IN.format(name=name, body=body))
        (bin_dir / name).chmod(0o755)
    runner = tmp_path / "build" / "bin" / "bk_cuda"
    runner.parent.mkdir(parents=True)
    runner.write_text("not a program: the stand-ins never run it\n")
    (tmp_path / "case" / "n1x").mkdir(parents=True)
    (tmp_path / "case" / "n1x" / "manifest.json").write_text("{}\n")

    def run(script, *args):
        log.unlink(missing_ok=True)
        done = subprocess.run([str(script), *map(str, args)], capture_output=True, text=True, cwd=tmp_path, timeout=60,
                              env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                                   "BK_STANDIN_LOG": str(log), "BK_BUILD_DIR": ""})
        return done, log.read_text().splitlines() if log.exists() else []

    run.tmp_path = tmp_path
    return run


@pytest.mark.parametrize("args, message", [
    (["--verbose"], "unknown option --verbose"),
    (["a", "b"], "one NAME at most"),
    ([""], "NAME is empty"),
    (["--build-dir"], "--build-dir needs a directory"),
], ids=["unknown-option", "two-names", "empty-name", "build-dir-without-a-directory"])
def test_sass_dump_usage_errors_exit_2(tools, args, message):
    done, calls = tools(SASS_DUMP, *args)
    assert done.returncode == 2 and calls == [], done.stderr
    lines = done.stderr.splitlines()
    assert lines[0] == "usage: scripts/sass_dump.sh [--build-dir DIR] [NAME]", lines
    assert len(lines) == 2 and lines[1].startswith(f"sass_dump.sh: error: {message}"), lines


def test_sass_dump_without_a_runner_names_the_build(tools):
    done, calls = tools(SASS_DUMP, "--build-dir", tools.tmp_path / "nothing")
    assert done.returncode == 1 and calls == [], done.stderr
    assert "bin/bk_cuda is missing (cmake --preset cuda && cmake --build --preset cuda" in done.stderr


def test_sass_dump_shows_the_kernels_whose_name_holds_the_name(tools):
    done, calls = tools(SASS_DUMP, "--build-dir", tools.tmp_path / "build", "op00_saxpy_naive")
    assert done.returncode == 0 and calls == [f"cuobjdump -sass {tools.tmp_path / 'build' / 'bin' / 'bk_cuda'}"]
    lines = done.stdout.splitlines()
    assert lines[0].startswith("# sass_dump: ") and lines[0].endswith(
        ": 1 kernel(s) whose name contains 'op00_saxpy_naive' (cuobjdump -sass)"), lines[0]
    assert lines[1:] == ["\t\tFunction : _Z16op00_saxpy_naiveifPKfPf", '\t.headerflags\t@"EF_CUDA_SM86"',
                         "        /*0000*/                   LDG.E R2, [R2.64] ;",
                         "        /*0010*/                   STG.E [R4.64], R7 ;", "\t\t.........."]


def test_sass_dump_without_a_name_shows_every_kernel(tools):
    done, _ = tools(SASS_DUMP, "--build-dir", tools.tmp_path / "build")
    assert done.returncode == 0, done.stderr
    assert [line.strip() for line in done.stdout.splitlines() if "Function :" in line] == [
        "Function : _Z16op00_saxpy_naiveifPKfPf", "Function : _Z9other_kerv"]
    assert "Fatbin" not in done.stdout and "2 kernel(s) (cuobjdump -sass)" in done.stdout.splitlines()[0]


def test_sass_dump_of_a_name_no_kernel_has_lists_the_kernels(tools):
    done, _ = tools(SASS_DUMP, "--build-dir", tools.tmp_path / "build", "no_such_kernel")
    assert done.returncode == 1 and done.stdout == "", done.stdout
    assert done.stderr.splitlines()[1:] == ["  _Z16op00_saxpy_naiveifPKfPf", "  _Z9other_kerv"], done.stderr
    assert "has 'no_such_kernel' in its name; its kernels:" in done.stderr.splitlines()[0]


def test_sass_dump_on_the_real_build():
    """The real bk_cuda and cuobjdump: skipped, with the reason, where either is missing (CI has no CUDA)."""
    runner = REPOSITORY / "build" / "cuda" / "bin" / "bk_cuda"
    if not runner.is_file() or shutil.which("cuobjdump") is None:
        pytest.skip(f"needs the built {runner.relative_to(REPOSITORY)} and cuobjdump on PATH (the CUDA toolkit)")
    env = {**os.environ, "BK_BUILD_DIR": ""}
    named = subprocess.run([str(SASS_DUMP), "op00_saxpy_naive"], capture_output=True, text=True, env=env, timeout=60)
    assert named.returncode == 0, named.stderr
    functions = [line for line in named.stdout.splitlines() if "Function :" in line]
    assert len(functions) == 1 and "op00_saxpy_naive" in functions[0], functions
    assert any("LDG" in line for line in named.stdout.splitlines()) and "STG" in named.stdout
    every = subprocess.run([str(SASS_DUMP)], capture_output=True, text=True, env=env, timeout=60)
    reference = subprocess.run(["cuobjdump", "-sass", str(runner)], capture_output=True, text=True, timeout=60)
    assert every.stdout.count("Function :") == reference.stdout.count("Function :") > 0


@pytest.mark.parametrize("args, message", [
    (["op00_saxpy", "naive"], "OP, VARIANT and CASE_DIR are needed (got 2 arguments)"),
    (["--iters", "3", "op00_saxpy", "naive", "case/n1x"], "unknown option --iters"),
    (["op00_saxpy", "na ive", "case/n1x"], "'na ive' is not an op or variant name"),
    (["--clock-control", "fixed", "op00_saxpy", "naive", "case/n1x"],
     "--clock-control 'fixed' is not one of none base (ncu's values under which it profiles; its reset, \"Reset GPU "
     "clocks and exit\", profiles nothing)"),
    (["--clock-control", "reset", "op00_saxpy", "naive", "case/n1x"],
     "--clock-control 'reset' is not one of none base"),
    (["--clock-control=", "op00_saxpy", "naive", "case/n1x"], "--clock-control '' is not one of none base"),
    (["op00_saxpy", "naive", "case/n1x", "--clock-control"], "--clock-control needs a value"),
], ids=["two-arguments", "unknown-option", "not-a-name", "unknown-clock-control", "reset-clock-control",
        "empty-clock-control", "clock-control-without-a-value"])
def test_profile_cuda_usage_errors_exit_2(tools, args, message):
    """Refused before the runner, the case and the device are looked at: no stand-in (ncu, uv) is started."""
    done, calls = tools(PROFILE_CUDA, *args)
    assert done.returncode == 2 and calls == [], done.stderr
    usage = ("usage: scripts/profile_cuda.sh [--build-dir DIR] [--out-dir DIR] [--clock-control VALUE] "
             "OP VARIANT CASE_DIR")
    assert done.stderr.splitlines()[0] == usage, done.stderr
    assert done.stderr.splitlines()[1].startswith(f"profile_cuda.sh: error: {message}"), done.stderr


@pytest.mark.parametrize("build, case, message", [
    ("nothing", "case/n1x", "bin/bk_cuda is missing (cmake --preset cuda && cmake --build --preset cuda"),
    ("build", "case", "case is not a case directory (no manifest.json)"),
], ids=["no-runner", "not-a-case"])
def test_profile_cuda_refuses_what_is_missing_before_the_device(tools, build, case, message):
    done, calls = tools(PROFILE_CUDA, "--build-dir", tools.tmp_path / build, "op00_saxpy", "naive", case)
    assert done.returncode == 1 and calls == [] and message in done.stderr, done.stderr


@pytest.mark.parametrize("layout", ["foreign-files", "symbolic-link", "a-file"])
def test_profile_cuda_refuses_an_output_directory_not_its_own(tools, layout):
    """Refused in one line, exit 1, before ncu or the wrapper is started; nothing is deleted."""
    target = tools.tmp_path / "out" / "op00_saxpy" / "naive" / "n1x"
    target.parent.mkdir(parents=True)
    if layout == "foreign-files":
        target.mkdir()
        (target / "keep").write_text("someone's\n")
    elif layout == "symbolic-link":
        (tools.tmp_path / "elsewhere").mkdir()
        target.symlink_to(tools.tmp_path / "elsewhere")
    else:
        target.write_text("a file\n")
    done, calls = tools(PROFILE_CUDA, "--build-dir", tools.tmp_path / "build", "--out-dir", tools.tmp_path / "out",
                        "op00_saxpy", "naive", "case/n1x")
    assert done.returncode == 1 and calls == [], done.stderr
    assert "refused, nothing deleted" in done.stderr and len(done.stderr.splitlines()) == 1, done.stderr
    if layout == "foreign-files":
        assert (target / "keep").read_text() == "someone's\n"


def test_profile_cuda_empties_its_own_directory_and_passes_the_wrappers_75_on(tools):
    """A directory with the script's mark is emptied (the mark kept), then the device command starts through
    scripts/with_device.py: here the stand-in uv answers as for a busy card, and the script exits 75, its report
    not made."""
    target = tools.tmp_path / "out" / "op00_saxpy" / "naive" / "n1x"
    (target / "run").mkdir(parents=True)
    (target / ".profile_cuda").write_text("")
    (target / "run" / "timing.json").write_text("{}\n")
    done, calls = tools(PROFILE_CUDA, "--build-dir", tools.tmp_path / "build", "--out-dir",
                        tools.tmp_path / "out", "op00_saxpy", "naive", "case/n1x")
    assert done.returncode == 75, done.stdout + done.stderr
    assert not (target / "run").exists() and (target / ".profile_cuda").exists()
    uv = [call for call in calls if call.startswith("uv ")]
    assert len(uv) == 1 and uv[0].startswith("uv run python scripts/with_device.py cuda -- ncu --clock-control none "
                                             "--cache-control all -o "), calls
    assert uv[0].endswith("--warmup 0 --iters 1") and "--measure" not in uv[0], uv
    assert "the device was not available: nothing ran" in done.stderr


@pytest.mark.parametrize("args, value", [
    ([], "none"),
    (["--clock-control", "base"], "base"),
    (["--clock-control=base"], "base"),
    (["--clock-control", "none"], "none"),
], ids=["default", "base", "base-with-equals", "none-given"])
def test_profile_cuda_passes_the_clock_control_to_ncu_and_prints_it(tools, args, value):
    """ncu gets --clock-control VALUE (none without the option), and the output names the value used in its own line;
    for base, and not for none, that line says ncu changes the GPU's clock state for the run. The stand-in uv answers
    as for a busy card, so nothing runs: the lines printed before the device command are what is checked."""
    done, calls = tools(PROFILE_CUDA, "--build-dir", tools.tmp_path / "build", "--out-dir", tools.tmp_path / "out",
                        *args, "op00_saxpy", "naive", "case/n1x")
    assert done.returncode == 75, done.stdout + done.stderr
    uv = [call for call in calls if call.startswith("uv ")]
    assert len(uv) == 1 and uv[0].startswith("uv run python scripts/with_device.py cuda -- ncu --clock-control "
                                             f"{value} --cache-control all -o "), calls
    assert f" ncu --clock-control {value} --cache-control all -o " in done.stdout.splitlines()[0], done.stdout
    clock = [line for line in done.stdout.splitlines() if line.startswith("clock control: ")]
    assert len(clock) == 1 and clock[0].startswith(f"clock control: {value} (ncu --help: "), done.stdout
    changes = "ncu changes the GPU's clock state for this run"
    assert (changes in clock[0]) == (value != "none"), clock


# --- scripts/tt_disasm.sh ----------------------------------------------------------------------------------------

# A stand-in riscv-tt-elf-objdump: logs its arguments, prints objdump's layout (a file header, then the disassembly);
# with BK_STANDIN_OBJDUMP_FAIL set it fails as objdump does, naming itself by the path it was started with.
OBJDUMP = '''#!/bin/sh
echo "objdump $*" >> "$BK_STANDIN_LOG"
if [ -n "$BK_STANDIN_OBJDUMP_FAIL" ]; then echo "$0: $2: file format not recognized" >&2; exit 1; fi
printf '\\n%s:     file format elf32-littleriscv\\n\\n\\nDisassembly of section .text:\\n\\n' "$2"
printf '00006c90 <_start>:\\n    6c90:\\tc0438001          \\tsfpload\\tL1,0,0,7 # %s\\n' "{mark}"
'''
SAXPY_KERNEL = "op00_saxpy_naive"
ROLES = {"trisc0": "unpack", "trisc1": "math", "trisc2": "pack"}


def _objdump(root, mark):
    path = root / "runtime" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-objdump"
    path.parent.mkdir(parents=True)
    path.write_text(OBJDUMP.format(mark=mark))
    path.chmod(0o755)


@pytest.fixture
def tt_build(tmp_path):
    """run(*args, root=None, **environment) -> (completed process, objdump's calls): tt_disasm.sh on a stand-in build
    directory (build/: CMakeCache.txt naming the stand-in root metal/, whose objdump prints "configured"; a kernel cache
    whose op00_saxpy_naive has two directories, under two build keys, of three TRISCs each, a data movement kernel and
    a kernel without the loaded copies), with BK_BUILD_DIR empty and TT_METAL_RUNTIME_ROOT unset unless root is
    given."""
    build, root, log = tmp_path / "build", tmp_path / "metal", tmp_path / "calls.log"
    _objdump(root, "configured")
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nBK_TT_METAL_HOME:PATH={root}\n")
    kernels = build / "tt-cache"
    for key, kernel_hash in (("tt-metal-cache2047", "2242"), ("tt-metal-cache1298", "1111")):
        for trisc in ROLES:
            directory = kernels / key / "kernels" / SAXPY_KERNEL / kernel_hash / trisc
            directory.mkdir(parents=True)
            for name in (f"{trisc}.elf", f"{trisc}.elf.xip.elf", f"{trisc}.elf.log"):
                (directory / name).write_text("not an ELF: the stand-in objdump never reads it\n")
    for directory, name in ((f"{SAXPY_KERNEL}_read/1804/brisc", "brisc.elf"), ("linked_only/9/trisc0", "trisc0.elf")):
        (kernels / "tt-metal-cache2047" / "kernels" / directory).mkdir(parents=True)
        (kernels / "tt-metal-cache2047" / "kernels" / directory / name).write_text("")

    def run(*args, root=None, **environment):
        log.unlink(missing_ok=True)
        env = {name: value for name, value in os.environ.items() if name != "TT_METAL_RUNTIME_ROOT"}
        env.update({"BK_BUILD_DIR": "", "BK_STANDIN_LOG": str(log), "BK_STANDIN_OBJDUMP_FAIL": "", **environment})
        if root is not None:
            env["TT_METAL_RUNTIME_ROOT"] = str(root)
        done = subprocess.run([str(TT_DISASM), *map(str, args)], capture_output=True, text=True, timeout=60, env=env)
        return done, log.read_text().splitlines() if log.exists() else []

    run.build, run.root, run.tmp_path = build, root, tmp_path
    return run


@pytest.mark.parametrize("args, message", [
    ([], "KERNEL is needed"),
    (["a", "b"], "one KERNEL only"),
    (["--verbose", "a"], "unknown option --verbose"),
    (["--build-dir"], "--build-dir needs a directory"),
    (["op00-saxpy"], "'op00-saxpy' is not a kernel name"),
], ids=["no-kernel", "two-kernels", "unknown-option", "build-dir-without-a-directory", "not-a-name"])
def test_tt_disasm_usage_errors_exit_2(tt_build, args, message):
    done, calls = tt_build(*args)
    assert done.returncode == 2 and calls == [], done.stderr
    lines = done.stderr.splitlines()
    assert lines[0] == "usage: scripts/tt_disasm.sh [--build-dir DIR] KERNEL", lines
    assert len(lines) == 2 and lines[1].startswith(f"tt_disasm.sh: error: {message}"), lines


@pytest.mark.parametrize("build, kernel, message", [
    ("nothing", SAXPY_KERNEL, "tt-cache is not there: no kernel has been compiled with this build; a kernel is "
                              "compiled the first time a run uses it"),
    ("build", "no_such_kernel", "no TRISC ELF of no_such_kernel in "),
    ("build", f"{SAXPY_KERNEL}_read", "it is a data movement kernel (its directories: brisc), which this script does "
                                      "not disassemble"),
    ("build", "linked_only", "has trisc<N>.elf in "),
], ids=["no-cache", "never-compiled", "data-movement-kernel", "not-loaded"])
def test_tt_disasm_without_an_elf_exits_1_saying_why(tt_build, build, kernel, message):
    done, calls = tt_build("--build-dir", tt_build.tmp_path / build, kernel)
    assert done.returncode == 1 and calls == [] and done.stdout == "", done.stderr
    assert message in done.stderr and len(done.stderr.splitlines()) == 1, done.stderr
    if kernel in ("no_such_kernel", SAXPY_KERNEL):
        assert ("uv run python scripts/with_device.py tt --wait 30 -- uv run python scripts/profile_tt.py <op> "
                "<variant> <case_dir>") in done.stderr


def test_tt_disasm_shows_every_trisc_elf_of_the_kernel_under_one_header_each(tt_build):
    """Both build keys' directories, sorted; each TRISC's loaded copy (.elf.xip.elf), never the linker's .elf; objdump
    -d of the configured root; its file header left out; the root's path nowhere."""
    done, calls = tt_build("--build-dir", tt_build.build, SAXPY_KERNEL)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0].startswith("# tt_disasm: ") and lines[0].endswith(
        f"/tt-cache: 6 TRISC ELF file(s) of {SAXPY_KERNEL} (riscv-tt-elf-objdump -d, the SFPI toolchain's)"), lines[0]
    wanted = [f"tt-cache/{key}/kernels/{SAXPY_KERNEL}/{kernel_hash}/{trisc}/{trisc}.elf.xip.elf"
              for key, kernel_hash in (("tt-metal-cache1298", "1111"), ("tt-metal-cache2047", "2242"))
              for trisc in ROLES]
    headers = [line for line in lines if line.startswith("## ")]
    assert headers == [f"## {path.split('/')[-2]} ({ROLES[path.split('/')[-2]]}): {path}" for path in wanted], headers
    assert calls == [f"objdump -d {tt_build.build / path}" for path in wanted], calls
    for index in (line for line, text in enumerate(lines) if text.startswith("## ")):
        assert lines[index + 1:index + 5] == ["Disassembly of section .text:", "", "00006c90 <_start>:",
                                              "    6c90:\tc0438001          \tsfpload\tL1,0,0,7 # configured"]
    assert "file format" not in done.stdout
    assert str(tt_build.root) not in done.stdout + done.stderr


def test_tt_disasm_takes_the_runtime_root_before_the_configured_one(tt_build):
    other = tt_build.tmp_path / "other"
    _objdump(other, "runtime root")
    done, _ = tt_build("--build-dir", tt_build.build, SAXPY_KERNEL, root=other)
    assert done.returncode == 0 and done.stdout.count("# runtime root") == 6 and "# configured" not in done.stdout


def test_tt_disasm_never_prints_the_root(tt_build):
    """objdump's own message names it by its path: shown with the root replaced. A root without the disassembler and a
    build that names no root: exit 1, the root's path not printed either."""
    failed, _ = tt_build("--build-dir", tt_build.build, SAXPY_KERNEL, BK_STANDIN_OBJDUMP_FAIL="1")
    assert failed.returncode == 1 and failed.stdout.startswith("# tt_disasm: "), failed.stderr
    assert "<TT-Metalium root>/runtime/sfpi/compiler/bin/riscv-tt-elf-objdump: " in failed.stderr
    empty = tt_build.tmp_path / "empty_root"
    empty.mkdir()
    missing, calls = tt_build("--build-dir", tt_build.build, SAXPY_KERNEL, root=empty)
    assert missing.returncode == 1 and calls == [], missing.stderr
    assert "the disassembler runtime/sfpi/compiler/bin/riscv-tt-elf-objdump is not in the TT-Metalium root " \
           "($TT_METAL_RUNTIME_ROOT)" in missing.stderr
    (tt_build.build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    unknown, _ = tt_build("--build-dir", tt_build.build, SAXPY_KERNEL)
    assert unknown.returncode == 1 and "CMakeCache.txt has no BK_TT_METAL_HOME" in unknown.stderr
    for done in (failed, missing, unknown):
        assert str(tt_build.root) not in done.stdout + done.stderr and str(empty) not in done.stdout + done.stderr


def test_tt_disasm_reads_the_build_cache_only(tt_build):
    """HOME holds op00_saxpy_naive's ELFs in the TT runtime's default cache (<HOME>/.cache/tt-metal-cache/<build
    key>/kernels/...) and under the build cache's naming (<HOME>/.cache/tt-metal-cache<build key>/kernels/...): only
    the build's six ELFs are shown and disassembled, a build without a cache still has none, and no path of HOME is
    printed."""
    home = tt_build.tmp_path / "home"
    for key, kernel_hash in (("tt-metal-cache/2047", "3333"), ("tt-metal-cache2047", "4444")):
        decoy = home / ".cache" / key / "kernels" / SAXPY_KERNEL / kernel_hash / "trisc0" / "trisc0.elf.xip.elf"
        decoy.parent.mkdir(parents=True)
        decoy.write_text("not an ELF: a decoy in the home directory's default cache\n")
    done, calls = tt_build("--build-dir", tt_build.build, SAXPY_KERNEL, HOME=str(home))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0].endswith(f"/tt-cache: 6 TRISC ELF file(s) of {SAXPY_KERNEL} "
                                                "(riscv-tt-elf-objdump -d, the SFPI toolchain's)"), done.stdout
    headers = [line for line in done.stdout.splitlines() if line.startswith("## ")]
    assert len(headers) == 6 and all(line.split(": ", 1)[1].startswith("tt-cache/") for line in headers), headers
    assert len(calls) == 6 and all(call.startswith(f"objdump -d {tt_build.build}/tt-cache/") for call in calls), calls
    nothing, calls = tt_build("--build-dir", tt_build.tmp_path / "nothing", SAXPY_KERNEL, HOME=str(home))
    assert nothing.returncode == 1 and calls == [] and "tt-cache is not there" in nothing.stderr, nothing.stderr
    for run in (done, nothing):
        assert str(home) not in run.stdout + run.stderr


def test_tt_disasm_on_the_real_build():
    """The real build/tt cache and the SFPI objdump: skipped, with the reason, where the build has not compiled
    op00_saxpy_naive (CI has no TT build; a fresh build compiles it in its first run)."""
    build = REPOSITORY / "build" / "tt"
    found = sorted((build / "tt-cache").glob(f"*/kernels/{SAXPY_KERNEL}/*/trisc[0-9]/trisc[0-9].elf.xip.elf"))
    if not found or not (build / "CMakeCache.txt").is_file():
        pytest.skip(f"needs {SAXPY_KERNEL}'s TRISC ELFs in build/tt/tt-cache (a configured tt build that has run it "
                    f"once: scripts/profile_tt.py)")
    done = subprocess.run([str(TT_DISASM), SAXPY_KERNEL], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "BK_BUILD_DIR": ""})
    assert done.returncode == 0, done.stderr
    headers = [line for line in done.stdout.splitlines() if line.startswith("## ")]
    assert len(headers) == len(found) and len(found) % 3 == 0, (headers, found)
    assert [header.split()[1] for header in headers] == [path.parent.name for path in found]
    math = done.stdout.split("## trisc1 (math): ")[1].split("## ")[0]
    assert any(line.split("\t")[2:3] and line.split("\t")[2].startswith("sfp") for line in math.splitlines()), \
        "no SFPU instruction in trisc1's code"
    for name in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"):
        if os.environ.get(name):
            assert os.environ[name] not in done.stdout + done.stderr


# --- scripts/profile_tt.py ---------------------------------------------------------------------------------------


def _load_profile_tt():
    spec = importlib.util.spec_from_file_location("profile_tt", PROFILE_TT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pt = _load_profile_tt()

# The header line of the device profiler's record (cpp_device_perf_report.csv) of a bk_tt run at the pinned
# TT-Metalium, as it stands.
RECORD_HEADER = (
    "GLOBAL CALL COUNT,METAL TRACE ID,METAL TRACE REPLAY SESSION ID,DEVICE ID,DEVICE ARCH,OP NAME,CORE COUNT,"
    "AVAILABLE WORKER CORE COUNT,DEVICE TRACE FIRMWARE DURATION [ns],DEVICE TRACE KERNEL DURATION [ns],"
    "DEVICE KERNEL FIRST TO LAST START [ns],DEVICE FW DURATION [ns],DEVICE FW START CYCLE,DEVICE FW END CYCLE,"
    "DEVICE KERNEL DURATION [ns],DEVICE KERNEL START CYCLE,DEVICE KERNEL END CYCLE,"
    "DEVICE KERNEL DURATION DM START [ns],DEVICE KERNEL DM START CYCLE,DEVICE KERNEL DM END CYCLE,"
    "DEVICE BRISC KERNEL DURATION [ns],DEVICE NCRISC KERNEL DURATION [ns],DEVICE TRISC0 KERNEL DURATION [ns],"
    "DEVICE TRISC1 KERNEL DURATION [ns],DEVICE TRISC2 KERNEL DURATION [ns],DEVICE ERISC KERNEL DURATION [ns],"
    "DEVICE QUASAR_DM KERNEL DURATION [ns],DEVICE QUASAR_DM KERNEL START CYCLE,DEVICE QUASAR_DM KERNEL END CYCLE,"
    "DEVICE QUASAR_NEO_TRISC KERNEL DURATION [ns],DEVICE QUASAR_NEO_TRISC KERNEL START CYCLE,"
    "DEVICE QUASAR_NEO_TRISC KERNEL END CYCLE,DEVICE DM FW DURATION [ns],DEVICE TRISC FW DURATION [ns],"
    "OP TO OP LATENCY [ns],OP TO OP LATENCY BR/NRISC START [ns]")
# Each RISC's own duration, as an offset from the program's; ERISC has none (empty), QUASAR_NEO_TRISC one that the
# summary leaves out.
RISC_OFFSETS = {"BRISC": -1000, "NCRISC": -100, "TRISC0": -700, "TRISC1": -400, "TRISC2": -1001}
RECORD_ROW = '''
def record_row(call, duration):
    """A row of the record: program call (GLOBAL CALL COUNT), its kernel duration, each RISC's at its offset."""
    row = dict.fromkeys(RECORD_HEADER.split(","), "")
    row.update({"GLOBAL CALL COUNT": str(call), "DEVICE ID": "0", "DEVICE ARCH": "blackhole", "CORE COUNT": "1",
                "AVAILABLE WORKER CORE COUNT": "110", "DEVICE KERNEL DURATION [ns]": str(duration),
                "DEVICE QUASAR_NEO_TRISC KERNEL DURATION [ns]": str(duration + 5)})
    for risc, offset in RISC_OFFSETS.items():
        row[f"DEVICE {risc} KERNEL DURATION [ns]"] = str(duration + offset)
    return row
'''
exec(RECORD_ROW)  # record_row, here and in the stand-in bk_tt


def durations_of(launch, program, warmup):
    """The stand-in's kernel duration of a program in a launch (from 0): the warm-up launches' far above the timed."""
    return 9_000_000 + launch if launch < warmup else 500_000 + 1000 * program + (launch * 37) % 11


def made_record(launch_durations):
    """The rows of a record: per launch, per program (GLOBAL CALL COUNT 1024, 2048, ...), its duration."""
    return [record_row(1024 * (index + 1), duration) for durations in launch_durations
            for index, duration in enumerate(durations)]


def test_the_record_is_cut_into_launches_and_the_warm_up_left_out():
    """Two programs, two warm-up launches and three timed: each program's figures over its three timed launches only;
    the per-RISC columns that have values, ERISC said to have none, the QUASAR columns left out."""
    warmup = 2
    launch_durations = [[durations_of(launch, program, warmup) for program in (1, 2)] for launch in range(5)]
    rows = made_record(launch_durations)
    path = Path("record.csv")
    programs, blocks = pt.launches(rows, warmup, 3, path)
    assert programs == [1024, 2048] and len(blocks) == 5
    lines = pt.program_lines(RECORD_HEADER.split(","), programs, blocks, warmup, path)
    for index, program in enumerate((1, 2)):
        timed = [durations[index] for durations in launch_durations[warmup:]]
        figures = f"{min(timed)} / {statistics.median(timed)} / {max(timed)}"
        assert lines[2 * index] == (f"program {program} (GLOBAL CALL COUNT {1024 * program}: runtime id {program}, "
                                    f"device 0): 2 warm-up launches, 3 timed; DEVICE KERNEL DURATION [ns] over the "
                                    f"timed, min / median / max: {figures}")
        risc = "; ".join(f"{name} {min(timed) + offset} / {statistics.median(timed) + offset} / {max(timed) + offset}"
                         for name, offset in RISC_OFFSETS.items())
        assert lines[2 * index + 1] == ("  per RISC (DEVICE <RISC> KERNEL DURATION [ns]) over the timed, min / median "
                                        f"/ max: {risc}; ERISC no value")
    assert "QUASAR" not in " ".join(lines) and "9000000" not in " ".join(lines)


def test_each_timed_launch_s_sum_is_compared_with_its_iters_ms_exactly():
    warmup = 1
    launch_durations = [[durations_of(launch, program, warmup) for program in (1, 2)] for launch in range(4)]
    programs, blocks = pt.launches(made_record(launch_durations), warmup, 3, Path("record.csv"))
    sums = [sum(durations) for durations in launch_durations[warmup:]]
    lines, equal = pt.comparison(programs, blocks, warmup, [total / 1e6 for total in sums], Path("record.csv"))
    assert equal and lines == ["equal to timing.json iters_ms: 3 of 3 (each timed launch's DEVICE KERNEL DURATION [ns] "
                               "summed over its 2 program(s), divided by 1e6, compared with ==)"]
    near = [total / 1e6 for total in sums]
    near[1] = float(np.nextafter(near[1], 1.0))  # one ulp off: not equal
    lines, equal = pt.comparison(programs, blocks, warmup, near, Path("record.csv"))
    assert not equal and lines[0].startswith("equal to timing.json iters_ms: 2 of 3 ")
    assert lines[1] == (f"not equal: first at timed launch 2 (launch 3 of 4): the programs' sum {sums[1]} ns / 1e6 = "
                        f"{sums[1] / 1e6!r}, iters_ms {near[1]!r}")


@pytest.mark.parametrize("change, message", [
    ("a-row-missing", "has 9 rows of 2 program(s), not 5 launches (2 warm-up, 3 timed: timing.json) of each"),
    ("programs-out-of-order", "launch 3's rows (5 to 6) are of GLOBAL CALL COUNT [2048, 1024], not [1024, 2048]"),
    ("not-an-integer", "GLOBAL CALL COUNT: 'one' is not an integer"),
])
def test_a_record_not_as_described_is_refused(change, message):
    rows = made_record([[durations_of(launch, program, 2) for program in (1, 2)] for launch in range(5)])
    if change == "a-row-missing":
        del rows[3]
    elif change == "programs-out-of-order":
        rows[4], rows[5] = rows[5], rows[4]
    else:
        rows[0]["GLOBAL CALL COUNT"] = "one"
    with pytest.raises(pt.CheckError, match=None) as raised:
        pt.launches(rows, 2, 3, Path("record.csv"))
    assert message in str(raised.value), str(raised.value)


@pytest.mark.parametrize("timing, message", [
    ({"timer": "none", "warmup": 2, "iters_ms": []}, "timer 'none', not tt_device_profiler: the run timed nothing"),
    ({"timer": "tt_device_profiler", "warmup": 2, "iters_ms": [0.5, 0.5]}, "iters_ms 2 values"),
    ({"timer": "tt_device_profiler", "warmup": 1, "iters_ms": [0.5, 0.5, 0.5]}, "warmup 1"),
])
def test_a_timing_json_not_of_the_run_is_refused(tmp_path, timing, message):
    (tmp_path / "timing.json").write_text(json.dumps(timing))
    with pytest.raises(pt.CheckError) as raised:
        pt.read_timing(tmp_path / "timing.json", 2, 3)
    assert message in str(raised.value), str(raised.value)


# A stand-in bk_tt: logs its arguments; `describe` prints a kernel variant's description, its format
# $BK_STANDIN_FORMAT (default Float16_b); `run` writes timing.json and the profiler's files for $BK_STANDIN_PROGRAMS
# programs (default 1), iters_ms the sums / 1e6 but one ulp more at the timed launch $BK_STANDIN_SKEW (from 0), timer
# $BK_STANDIN_TIMER (default tt_device_profiler); with $BK_STANDIN_FAIL it exits 1 and writes nothing.
BK_TT = '''
import csv, json, os, statistics, sys
from pathlib import Path

with open(os.environ["BK_STANDIN_LOG"], "a") as log:
    log.write("bk_tt " + " ".join(sys.argv[1:]) + "\\n")
if sys.argv[1] == "describe":
    print("kind: kernel\\nmath_fidelity: HiFi4\\nformat: " + (os.environ.get("BK_STANDIN_FORMAT") or "Float16_b")
          + "\\nview: last_two")
    sys.exit(0)
if os.environ.get("BK_STANDIN_FAIL"):
    sys.exit("bk_tt: error: the stand-in fails")
options = dict(zip(sys.argv[3::2], sys.argv[4::2]))
warmup, iters = int(options["--warmup"]), int(options["--iters"])
programs, skew = int(os.environ.get("BK_STANDIN_PROGRAMS") or 1), int(os.environ.get("BK_STANDIN_SKEW") or -1)
out = Path(options["--out"])
logs = out / "tt_profiler" / ".logs"
logs.mkdir(parents=True)
rows, sums = [], []
for launch in range(warmup + iters):
    durations = [durations_of(launch, program, warmup) for program in range(1, programs + 1)]
    rows += [record_row(1024 * program, duration) for program, duration in enumerate(durations, 1)]
    if launch >= warmup:
        sums.append(sum(durations))
with open(logs / "cpp_device_perf_report.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, RECORD_HEADER.split(","), lineterminator="\\n")
    writer.writeheader()
    writer.writerows(rows)
(logs / "profile_log_device.csv").write_text("ARCH: blackhole, CHIP_FREQ[MHz]: 1350, Max Compute Cores: 120\\n"
                                             "PCIe slot, core_x, core_y, RISC processor type, timer_id\\n")
times = [total / 1e6 for total in sums]
if 0 <= skew < len(times):
    times[skew] = float(__import__("numpy").nextafter(times[skew], 1.0))
timer = os.environ.get("BK_STANDIN_TIMER") or "tt_device_profiler"
times = times if timer != "none" else []
(out / "timing.json").write_text(json.dumps({
    "backend": "tt", "op": sys.argv[2], "variant": options["--variant"], "case": Path(options["--case"]).name,
    "timer": timer, "warmup": warmup, "iters_ms": times, "median_ms": statistics.median(times) if times else None,
    "host_wall_ms": 1.0 if times else None}))
'''


@pytest.fixture
def profile_tt(tmp_path, monkeypatch, capsys):
    """script(*args, available=True, case=<n1x>, **stand_in) -> (exit status, stdout, stderr, calls): profile_tt.py's
    main in this process with --build-dir build (the stand-in bk_tt), --out-dir out, --warmup 2 --iters 3, op00_saxpy
    naive and the case, by default cases/op00_saxpy/n1x (64 float32 values of x and y that bfloat16 does not represent,
    a = 2), its device check a stand-in that logs its call and answers available or not; stand_in sets
    $BK_STANDIN_<NAME> (format, programs, skew, fail, timer). args come after those options and may replace them
    (argparse keeps the last)."""
    runner = tmp_path / "build" / "bin" / "bk_tt"
    runner.parent.mkdir(parents=True)
    source = "\n".join([f"#!{sys.executable}", f"RECORD_HEADER = {RECORD_HEADER!r}", f"RISC_OFFSETS = {RISC_OFFSETS!r}",
                        RECORD_ROW, __import__("inspect").getsource(durations_of), BK_TT])
    runner.write_text(source)
    runner.chmod(0o755)
    values = np.tile(np.float32([1.1, -2.2, 3.3, 0.7]), 16)
    case = tt_float32_path.write_case(tmp_path / "cases", "n1x", values, values[::-1].copy(), 2.0)
    log = tmp_path / "calls.log"

    def script(*args, available=True, case=case, **stand_in):
        log.unlink(missing_ok=True)

        def device_available():
            with open(log, "a") as calls:
                calls.write("device check\n")
            return available, "tt: available (stand-in)" if available else "tt: NOT AVAILABLE: busy (stand-in)"

        monkeypatch.setattr(pt, "device_available", device_available)
        monkeypatch.setenv("BK_STANDIN_LOG", str(log))
        monkeypatch.setenv("BK_BUILD_DIR", "")
        for name in ("format", "programs", "skew", "fail", "timer"):
            monkeypatch.setenv(f"BK_STANDIN_{name.upper()}", str(stand_in.get(name, "")))
        capsys.readouterr()
        status = pt.main([f"--build-dir={tmp_path / 'build'}", f"--out-dir={tmp_path / 'out'}", "--warmup", "2",
                          "--iters", "3", *map(str, args), "op00_saxpy", "naive", str(case)])
        captured = capsys.readouterr()
        return status, captured.out, captured.err, log.read_text().splitlines() if log.exists() else []

    script.case, script.own = case, tmp_path / "out" / "op00_saxpy" / "naive" / "n1x"
    return script


def figures_from(record, warmup, programs):
    """min / median / max of each program's DEVICE KERNEL DURATION [ns] over the timed launches of a record file, read
    with the csv module apart from the script."""
    with open(record, newline="") as file:
        rows = list(csv.DictReader(file))
    found = []
    for program in range(programs):
        timed = [int(row["DEVICE KERNEL DURATION [ns]"]) for row in rows[(warmup * programs + program)::programs]]
        found.append(f"{min(timed)} / {statistics.median(timed)} / {max(timed)}")
    return found


def test_profile_tt_runs_the_derived_case_and_summarises_its_record(profile_tt):
    """Float16_b inputs: the derived case (x and y rounded to bfloat16) under the script's directory is run, after
    the device check and `describe`; the chip frequency, the program's figures over the timed launches as the record
    holds them, the definition, the comparison (3 of 3) and what the run is not are printed."""
    status, out, err, calls = profile_tt()
    assert status == 0, out + err
    derived = profile_tt.own / "bf16_cases" / "op00_saxpy" / "n1x" / "kernel-x-y"
    assert calls[0] == "device check" and calls[1] == "bk_tt describe op00_saxpy --variant naive", calls
    assert calls[2] == (f"bk_tt run op00_saxpy --variant naive --case {derived} --out {profile_tt.own / 'run'} "
                        "--warmup 2 --iters 3") and len(calls) == 3, calls
    for name in ("x", "y"):
        rounded = np.load(derived / f"{name}.npy")
        assert (rounded.view(np.uint32) & 0xFFFF == 0).all() and not np.array_equal(
            rounded, np.load(profile_tt.case / f"{name}.npy"))
    lines = out.splitlines()
    assert any(line.startswith(f"case run: ") and line.endswith(f"{Path('op00_saxpy', 'n1x', 'kernel-x-y')}, the "
               "derived case of " + pt.shown(profile_tt.case) + " (ref/bf16_case.py: x, y rounded to bfloat16, the "
               "Float16_b inputs of `bk_tt describe`, and the reference recomputed from them)") for line in lines), out
    record = profile_tt.own / "run" / "tt_profiler" / ".logs" / "cpp_device_perf_report.csv"
    assert f"profiler record: {pt.shown(record)}: 5 rows, 1 program(s) x 5 launches (2 warm-up, 3 timed)" in lines
    assert any(line.startswith("chip frequency: CHIP_FREQ[MHz] 1350 (the first line of ") for line in lines), out
    (figures,) = figures_from(record, 2, 1)
    assert any(line.startswith("program 1 (GLOBAL CALL COUNT 1024: runtime id 1, device 0): 2 warm-up launches, 3 "
                               "timed; ") and line.endswith(f"min / median / max: {figures}") for line in lines), out
    assert lines[-3:] == [pt.DEFINITION, "equal to timing.json iters_ms: 3 of 3 (each timed launch's DEVICE KERNEL "
                          "DURATION [ns] summed over its 1 program(s), divided by 1e6, compared with ==)",
                          pt.NOT_COMPARED]
    assert pt.NO_STATE in lines and (profile_tt.own / ".profile_tt").is_file() and err == ""


def test_profile_tt_runs_a_variant_without_float16_b_inputs_on_the_case_itself(profile_tt):
    status, out, err, calls = profile_tt(format="Float32")
    assert status == 0, out + err
    assert f" --case {profile_tt.case} " in calls[2] and not (profile_tt.own / "bf16_cases").exists(), calls
    assert f"case run: {pt.shown(profile_tt.case)} (the case itself: the variant has no Float16_b input)" in out


def test_profile_tt_tells_two_programs_apart(profile_tt):
    status, out, err, _ = profile_tt(programs=2)
    assert status == 0, out + err
    record = profile_tt.own / "run" / "tt_profiler" / ".logs" / "cpp_device_perf_report.csv"
    figures = figures_from(record, 2, 2)
    for program, found in enumerate(figures, 1):
        assert any(line.startswith(f"program {program} (GLOBAL CALL COUNT {1024 * program}: runtime id {program}, "
                                   "device 0)") and line.endswith(found) for line in out.splitlines()), out
    assert "equal to timing.json iters_ms: 3 of 3 (each timed launch's DEVICE KERNEL DURATION [ns] summed over its 2 " \
           "program(s)" in out


def test_profile_tt_exits_1_naming_the_first_launch_not_equal(profile_tt):
    status, out, err, _ = profile_tt(skew=1)
    assert status == 1, out + err
    assert "equal to timing.json iters_ms: 2 of 3 " in out
    assert "not equal: first at timed launch 2 (launch 4 of 5): " in out
    assert err == "profile_tt: a timed launch's sum is not its iters_ms (the line above)\n"


def test_profile_tt_with_the_device_not_available_runs_and_makes_nothing(profile_tt):
    status, out, err, calls = profile_tt(available=False)
    assert status == 75 and out == "" and calls == ["device check"], calls
    assert err == "tt: NOT AVAILABLE: busy (stand-in)\nprofile_tt: the device was not available: nothing ran\n"
    assert not profile_tt.own.exists()


@pytest.mark.parametrize("build, case, message", [
    ("nothing", None, "/bin/bk_tt is missing (cmake --preset tt && cmake --build --preset tt, or --build-dir or "
                      "$BK_BUILD_DIR)"),
    (None, "cases", "cases is not a case directory (no manifest.json)"),
], ids=["no-runner", "not-a-case"])
def test_profile_tt_refuses_what_is_missing_before_the_device_check(profile_tt, tmp_path, build, case, message):
    arguments = [f"--build-dir={tmp_path / build}"] if build else []
    status, out, err, calls = profile_tt(*arguments, **({"case": tmp_path / case} if case else {}))
    assert status == 1 and calls == [] and out == "", err
    assert message in err and len(err.splitlines()) == 1, err


@pytest.mark.parametrize("layout", ["foreign-files", "symbolic-link", "a-file"])
def test_profile_tt_refuses_an_output_directory_not_its_own(profile_tt, layout):
    """Refused in one line, exit 1, before the device check; nothing is deleted."""
    target = profile_tt.own
    target.parent.mkdir(parents=True)
    if layout == "foreign-files":
        target.mkdir()
        (target / "keep").write_text("someone's\n")
    elif layout == "symbolic-link":
        (target.parent / "elsewhere").mkdir()
        target.symlink_to(target.parent / "elsewhere")
    else:
        target.write_text("a file\n")
    status, out, err, calls = profile_tt()
    assert status == 1 and calls == [] and out == "", err
    assert "refused, nothing deleted" in err and len(err.splitlines()) == 1, err
    if layout == "foreign-files":
        assert (target / "keep").read_text() == "someone's\n"


def test_profile_tt_empties_its_own_directory_but_its_mark(profile_tt):
    (profile_tt.own / "run" / "old").mkdir(parents=True)
    (profile_tt.own / ".profile_tt").write_text("")
    (profile_tt.own / "stale.txt").write_text("from an earlier run\n")
    status, out, err, _ = profile_tt()
    assert status == 0, out + err
    assert sorted(path.name for path in profile_tt.own.iterdir()) == [".profile_tt", "bf16_cases", "bk_tt.log", "run"]
    assert not (profile_tt.own / "run" / "old").exists()


@pytest.mark.parametrize("stand_in, message", [
    ({"fail": "1"}, "exited 1 (all it printed: "),
    ({"timer": "none"}, "timer 'none', not tt_device_profiler: the run timed nothing"),
], ids=["run-fails", "timed-nothing"])
def test_profile_tt_a_run_without_a_record_exits_1(profile_tt, stand_in, message):
    status, _, err, _ = profile_tt(**stand_in)
    assert status == 1 and message in err, err
    if "fail" in stand_in:
        assert "    bk_tt: error: the stand-in fails" in err.splitlines()


@pytest.mark.parametrize("args, message", [
    (["op00_saxpy", "naive"], "the following arguments are required: CASE_DIR"),
    (["--iters", "0", "op00_saxpy", "naive", "case"], "--warmup must be 0 or more and --iters 1 or more"),
    (["op00_saxpy", "na ive", "case"], "'na ive' is not an op or variant name"),
], ids=["two-arguments", "no-timed-launch", "not-a-name"])
def test_profile_tt_usage_errors_exit_2(args, message):
    done = subprocess.run([sys.executable, str(PROFILE_TT), *args], capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and done.stdout == "", done.stderr
    assert done.stderr.splitlines()[0].startswith("usage: profile_tt.py ") and message in done.stderr, done.stderr
