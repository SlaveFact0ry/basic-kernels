"""bk_vk's device facts (`bk_vk info`, CONTEXT §7: the Vulkan host wrapper's items) and its validation switch
(BK_VK_VALIDATION=1: the Vulkan validation layer with synchronisation validation; any message ends the run with
exit 1).

The tests are bk_vk's. Each takes one requested backend through the fixture listed (tests/conftest.py: the runner and
its `list`, after the session's device check) and is skipped, with that reason, for a backend other than vk, so that a
session that does not request vk collects them without error. When vk is requested and bk_vk is missing, the first
test of this module stands for it and the others are deselected (tests/conftest.py, one_stand_in_per_module).

- `bk_vk info`, with the switch unset: exit 0, nothing on stderr, and on stdout "key: value" lines, each key of KEYS
  and then of POWER_KEYS exactly once and nothing else, each value of its form; vendor_id 0x10de (NVIDIA),
  driver_version the one nvidia-smi gives, instance_version the version of the loader bk_vk was linked with
  (linked_loader: a loader that LD_LIBRARY_PATH or the search path put in its place fails this), validation off, and
  no line of the validation layer.
- With BK_VK_VALIDATION=1: the same, with validation on and the layer's versions (LAYER_KEYS), and no validation
  message (stderr empty). Any other value of the switch is a one-line error, exit 1.
- The switch is on when set: <build>/checks/bk_vk_validation_check (backends/vulkan/checks/validation_hazard.cpp)
  records a read-after-write hazard on purpose. With the switch it prints the layer's SYNC-HAZARD-READ_AFTER_WRITE
  message and exits 1 counting it; with a barrier in place of the hazard it prints nothing and exits 0; without the
  switch the layer is not loaded and the hazard goes unreported (exit 0).
- passthrough and zeros with the switch on two cases (op00_saxpy n1x, y in place; op02_softmax_ce model_b100, two
  outputs that are not in place): exit 0, nothing on stderr, passthrough's outputs the fp32 expected outputs bit for
  bit, zeros' all zero.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests import case_files
from tests.test_fake_runner import manifest_of

TIMEOUT = 60  # seconds; a run takes about half of one
VALIDATION = "BK_VK_VALIDATION"

VERSION = r"\d+\.\d+\.\d+"
NUMBER = r"\d+"
BOOLEAN = r"true|false"
NAMES = r"[a-z0-9_]+( [a-z0-9_]+)*"  # flag names, space-separated; a bit without a name as 0x...
MEMORY_TYPE = r"\d+:heap\d+:(none|[a-z0-9_]+(\|[a-z0-9_]+)*)"

# Every key `bk_vk info` prints, with the form of its value: CONTEXT §7's items (the device name, the driver and API
# versions, the subgroup sizes and operations, the float32 atomic adds, the timestamp period and valid bits, the
# workgroup and shared memory limits, the memory types with their heaps and property flags), then the runner's own:
# the compute queue it uses and how many queues its family has, whether robustBufferAccess and VK_KHR_shader_clock's
# device clock are enabled, the Vulkan loader's version (the instance version: which loader the dynamic linker found)
# and the validation switch; then, with validation, LAYER_KEYS, and last POWER_KEYS, the card's current pstate and
# maximum memory and SM clocks.
KEYS = {
    "device_name": r"\S.*",
    "vendor_id": r"0x[0-9a-f]+",
    "driver_version": r"\d+\.\d+\.\d+(\.\d+)?",
    "api_version": VERSION,
    "subgroup_size_min": NUMBER,
    "subgroup_size_max": NUMBER,
    "subgroup_supported_operations": NAMES,
    "shader_buffer_float32_atomic_add": BOOLEAN,
    "shader_shared_float32_atomic_add": BOOLEAN,
    "timestamp_period": r"\d+(\.\d+)?(e[+-]?\d+)?",
    "timestamp_valid_bits": NUMBER,
    "max_compute_work_group_size": r"\d+ \d+ \d+",
    "max_compute_work_group_invocations": NUMBER,
    "max_compute_shared_memory_size": NUMBER,
    "memory_types": f"{MEMORY_TYPE}( {MEMORY_TYPE})*",
    "compute_queue_family": NUMBER,
    "compute_queue_flags": NAMES,
    "compute_queue_count": NUMBER,  # the busy work between launches needs two (backends/vulkan/busy.h)
    "robust_buffer_access": BOOLEAN,
    "shader_device_clock": BOOLEAN,
    "instance_version": VERSION,
    "validation": r"on|off",
}
LAYER_KEYS = {"validation_layer_spec_version": VERSION, "validation_layer_implementation_version": NUMBER}
# Last, the card's state through NVML (common/include/bk/power_state.h), "unavailable (<reason>)" when it is not
# read; tests/test_runner_cli.py compares the maxima with nvidia-smi's.
POWER_KEYS = {"pstate": r"\d+|unknown|unavailable \(.+\)", "max_mem_clock_mhz": r"\d+|unavailable \(.+\)",
              "max_core_clock_mhz": r"\d+|unavailable \(.+\)"}
NVIDIA = "0x10de"
HAZARD = "SYNC-HAZARD-READ_AFTER_WRITE"
MESSAGE = re.compile(r"\[validation (warning|error)\] ")  # a validation message's line (vk/context.h)

CASES = [("op00_saxpy", "n1x"), ("op02_softmax_ce", "model_b100")]


def vk_found(listed, registry_backend):
    """The Discovery of bk_vk; a skip for any other backend (before listed(), so that a missing runner of another
    backend does not stand in here)."""
    if registry_backend != "vk":
        pytest.skip("bk_vk's own test: `info` and BK_VK_VALIDATION are the Vulkan runner's")
    return listed()


def environment(validation):
    """The session's environment with BK_VK_VALIDATION set to validation, or unset for None."""
    env = {key: value for key, value in os.environ.items() if key != VALIDATION}
    if validation is not None:
        env[VALIDATION] = validation
    return env


def run(command, *args, validation=None):
    return subprocess.run([*command, *map(str, args)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT, env=environment(validation))


def describe(done):
    return f"{' '.join(map(str, done.args))}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"


def parse_info(text):
    """{key: value} of `info`'s lines; each line "key: value", each key once."""
    found = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([a-z0-9_]+): (.*)", line)
        assert match, f"not a 'key: value' line: {line!r}"
        key, value = match.groups()
        assert key not in found, f"{key} printed twice"
        found[key] = value
    return found


def assert_info(done, validation):
    """`info`'s output: exit 0, nothing on stderr, exactly KEYS (and LAYER_KEYS with validation), every value of its
    form, and the values that must hold on this machine."""
    assert done.returncode == 0 and done.stderr == "", describe(done)
    info = parse_info(done.stdout)
    wanted = {**KEYS, **(LAYER_KEYS if validation else {}), **POWER_KEYS}
    assert list(info) == list(wanted), f"keys {list(info)}, not {list(wanted)}"
    wrong = {key: value for key, value in info.items() if not re.fullmatch(wanted[key], value)}
    assert not wrong, f"values not of their form: {wrong}"
    assert info["vendor_id"] == NVIDIA
    assert info["validation"] == ("on" if validation else "off")
    assert info["robust_buffer_access"] == "false"
    assert "compute" in info["compute_queue_flags"].split()
    assert int(info["subgroup_size_min"]) <= int(info["subgroup_size_max"])
    indices = [int(item.split(":")[0]) for item in info["memory_types"].split()]
    assert indices == list(range(len(indices))), info["memory_types"]
    assert tuple(map(int, info["instance_version"].split("."))) >= (1, 3, 0), "bk_vk needs a Vulkan 1.3 loader"
    return info


def loader_version(cache_text):
    """(the version, the real file) of the loader in a build's CMakeCache.txt text: Vulkan_LIBRARY, the library that
    cmake/BkShaders.cmake pins and bk_vk links, resolved to its real file, libvulkan.so.<version>; the version None
    when the cache names no loader or its file name carries no version."""
    match = re.search(r"^Vulkan_LIBRARY:FILEPATH=(.+)$", cache_text, re.M)
    if not match:
        return None, None
    real = Path(match.group(1)).resolve()
    version = re.fullmatch(r"libvulkan\.so\.(\d+\.\d+\.\d+)", real.name)
    return (version.group(1) if version else None), real


def linked_loader(found):
    """The loader bk_vk was linked with, from its build directory's CMakeCache.txt (loader_version). Not ldd's
    answer: ldd follows LD_LIBRARY_PATH as the run does, so it would agree with a loader put in the linked one's
    place; the build records the one it linked."""
    cache = found.runner.parent.parent / "CMakeCache.txt"
    assert cache.is_file(), f"{cache} is missing: the runner is not in a CMake build directory"
    version, real = loader_version(cache.read_text())
    assert version, f"{cache}: Vulkan_LIBRARY is no libvulkan.so.<version> file ({real})"
    return version, real


def test_loader_version_reads_the_real_file_name(tmp_path):
    (tmp_path / "libvulkan.so.1.2.3").write_bytes(b"")
    (tmp_path / "libvulkan.so.1").symlink_to("libvulkan.so.1.2.3")
    (tmp_path / "libvulkan.so").symlink_to("libvulkan.so.1")
    text = f"A:STRING=x\nVulkan_LIBRARY:FILEPATH={tmp_path / 'libvulkan.so'}\nB:BOOL=ON\n"
    assert loader_version(text) == ("1.2.3", tmp_path / "libvulkan.so.1.2.3")
    assert loader_version("A:STRING=x\n") == (None, None)
    (tmp_path / "other").symlink_to("libvulkan.so.1")
    assert loader_version(f"Vulkan_LIBRARY:FILEPATH={tmp_path / 'other'}\n")[0] == "1.2.3"


def test_info_prints_every_key_once_in_its_form(listed, registry_backend):
    found = vk_found(listed, registry_backend)
    info = assert_info(run(found.command, "info"), validation=False)
    version, real = linked_loader(found)
    assert info["instance_version"] == version, (
        f"the Vulkan loader that ran is {info['instance_version']}, not the one bk_vk was linked with, {real}: is "
        "LD_LIBRARY_PATH, or the dynamic linker's search path, giving another libvulkan.so.1?")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert smi.returncode == 0, smi.stderr
    assert info["driver_version"] in smi.stdout.split(), f"{info['driver_version']} is not nvidia-smi's {smi.stdout!r}"


def test_info_with_validation_has_the_layer_and_no_message(listed, registry_backend):
    found = vk_found(listed, registry_backend)
    assert_info(run(found.command, "info", validation="1"), validation=True)


@pytest.mark.parametrize("value", ["yes", "true", "2"])
def test_a_validation_value_other_than_1_or_0_is_an_error(listed, registry_backend, value):
    found = vk_found(listed, registry_backend)
    done = run(found.command, "info", validation=value)
    assert done.returncode == 1 and done.stdout == "", describe(done)
    assert done.stderr.splitlines() == [f"bk_vk: error: {VALIDATION} is '{value}': set it to 1 to turn validation on, "
                                        "or unset it (or 0)"], describe(done)


def check_command(found):
    path = found.runner.parent.parent / "checks" / "bk_vk_validation_check"
    assert path.is_file(), f"{path} is missing: it is built with the runner (backends/vulkan/CMakeLists.txt)"
    return (str(path),)


def test_validation_reports_a_hazard_and_ends_the_run_with_exit_1(listed, registry_backend):
    found = vk_found(listed, registry_backend)
    command = check_command(found)
    hazard = run(command, "hazard", validation="1")
    assert hazard.returncode == 1 and hazard.stdout == "", describe(hazard)
    lines = hazard.stderr.splitlines()
    messages = [line for line in lines if MESSAGE.match(line)]
    assert len(messages) == 1 and HAZARD in messages[0], describe(hazard)
    assert lines[-1] == ("bk_vk_validation_check: error: 1 validation message above (BK_VK_VALIDATION=1): any "
                         "validation message ends the run with exit 1"), describe(hazard)
    barrier = run(command, "barrier", validation="1")
    assert (barrier.returncode, barrier.stdout, barrier.stderr) == (0, "", ""), describe(barrier)
    unchecked = run(command, "hazard")
    assert (unchecked.returncode, unchecked.stdout, unchecked.stderr) == (0, "", ""), describe(unchecked)


@pytest.mark.parametrize("op, case", CASES, ids=["/".join(case) for case in CASES])
@pytest.mark.parametrize("variant", ["passthrough", "zeros"])
def test_the_direct_kinds_run_without_a_validation_message(listed, registry_backend, tmp_path, op, case, variant):
    found = vk_found(listed, registry_backend)
    source = case_files.cases_dir() / op / case
    assert (source / "manifest.json").is_file(), f"{source} is missing ({case_files.missing_message()})"
    out = tmp_path / "out"
    done = run(found.command, "run", op, "--variant", variant, "--case", source, "--out", out, validation="1")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", ""), describe(done)
    for name, entry in manifest_of(source)["expected"].items():
        written = np.load(out / f"{name}.npy")
        expected = np.load(source / entry["fp32"])
        assert written.dtype == np.float32 and written.shape == expected.shape, name
        if variant == "passthrough":
            assert written.tobytes() == expected.tobytes(), name
        else:
            assert not written.view(np.uint32).any(), name
