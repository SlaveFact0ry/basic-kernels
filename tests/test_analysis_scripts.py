"""scripts/sass_dump.sh and scripts/profile_cuda.sh without a device: their usage errors, a missing runner,
sass_dump.sh's filter by kernel name (a stand-in cuobjdump first on PATH, and the real one on the real build when both
are there), and profile_cuda.sh's output directory, refused or emptied before its device command (stand-ins of ncu and
uv first on PATH: the stand-in uv, which the script starts scripts/with_device.py with, answers as the wrapper does for
a busy card, exit 75, so no device command runs here).

- sass_dump.sh: unknown option, two names, an empty name, --build-dir without a directory: exit 2. No runner: exit 1
  naming the build command. A name no kernel has: exit 1 listing the kernels. A name: only the kernels whose name holds
  it, each from its "Function :" line to its line of dots, after one "#" line. No name: every kernel. On the real
  build (skipped with the reason when bk_cuda or cuobjdump is not there, as in CI): op00_saxpy_naive's SASS has LDG
  and STG, and the "Function :" lines are cuobjdump's.
- profile_cuda.sh: too few arguments, an unknown option, a name that is not one: exit 2. No runner, a case directory
  without manifest.json: exit 1. An output directory with files and no mark, a symbolic link, a file: exit 1, nothing
  deleted, uv never started. A marked directory: emptied but for its mark, then the device command through the
  wrapper, whose 75 is passed on.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
SASS_DUMP = REPOSITORY / "scripts" / "sass_dump.sh"
PROFILE_CUDA = REPOSITORY / "scripts" / "profile_cuda.sh"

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
], ids=["two-arguments", "unknown-option", "not-a-name"])
def test_profile_cuda_usage_errors_exit_2(tools, args, message):
    done, calls = tools(PROFILE_CUDA, *args)
    assert done.returncode == 2 and calls == [], done.stderr
    usage = "usage: scripts/profile_cuda.sh [--build-dir DIR] [--out-dir DIR] OP VARIANT CASE_DIR"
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
