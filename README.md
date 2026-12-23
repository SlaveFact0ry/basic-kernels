# basic-kernels

English | [한국어](README.ko.md)

basic-kernels implements the layers of
[*Deep Learning from Scratch*, vol. 1](https://github.com/WegraLee/deep-learning-from-scratch) as hand-written
kernels on three backends — CUDA, Vulkan compute, and Tenstorrent TT-Metalium — and compares the predicted cost,
the measured time, and the machine code of each op across the backends. A harness around the kernels checks every
kernel against a float64 NumPy reference derived from the book's code: it generates deterministic test cases, runs
each backend through one runner CLI, compares the outputs under per-backend tolerances, and times the op body with
device-side timers.

## Build

Requires CMake 3.24 or newer and Ninja. The presets use `clang++-20` as the C++ compiler and `g++-12` as the CUDA
host compiler. Every backend is off by default; each configure preset has a build preset of the same name.

| Preset | Backends | Runner |
| --- | --- | --- |
| `ref-only` | none (no GPU toolchain needed) | — |
| `cuda` | CUDA | `bk_cuda` |
| `vulkan` | Vulkan | `bk_vk` |
| `tt` | TT-Metalium | `bk_tt` |
| `all` | CUDA, Vulkan, TT-Metalium | all three |

```bash
cmake --preset <preset>
cmake --build --preset <preset>
```

Runners are written to `build/<preset>/bin/`. Machine-specific paths come from environment variables or CMake cache
variables (for example `TT_METAL_HOME` for the `tt` preset), never from committed files. The `vulkan` preset
compiles the shaders with `glslc` from the LunarG Vulkan SDK: set `VULKAN_SDK` to the SDK directory for the
machine's architecture (the one whose `bin/` holds `glslc`), or pass `-DVulkan_GLSLC_EXECUTABLE=<path of glslc>`.
After a build, `ctest --preset cuda` runs the CUDA runner's start-up checks of its registry, and
`ctest --preset vulkan` those of the Vulkan runner and checks the compiled SPIR-V modules; neither uses a GPU.
`bk_vk` uses the system's Vulkan headers and loader (`bk_vk info` prints the loader's version); with
`BK_VK_VALIDATION=1` it loads the Vulkan validation layer with synchronisation validation, and any validation message
ends the run with exit 1. `bk_vk run ... --spec <id>=<value>` sets a specialization constant of the run's shaders
(an id no shader declares is an error); `timing.json` records the values used under `spec`. A shader's storage
buffers are bound from the tensor's first element to the end of the guard region after it
(`backends/vulkan/op.h`): an access just past the end is caught, an access before the start is not (with NVIDIA
driver 580.196.11 it is dropped), and `length()` of a runtime array counts the guard too, so element counts come
from push constants.

The `tt` preset reads a TT-Metalium checkout and its build that other projects share, and never builds or changes
them: configure takes the checkout from `TT_METAL_HOME` (kept in the cache as `BK_TT_METAL_HOME`), links its `build/`
(`BK_TT_METAL_BUILD_DIR`), and stops unless the checkout is at the commit the harness is checked against
(`BK_TT_METAL_COMMIT`). `build/tt/bin/bk_tt` is a small launcher that links no TT library; it sets the TT runtime's
environment and only then loads the runner, `build/tt/libexec/libbk_tt_runner.so` (a shared library, not a program of
its own), since the TT library reads part of that environment while it initialises. It sets these for every command,
overwriting a value already there:

| Variable | Value |
| --- | --- |
| `TRACY_ONLY_LOCALHOST`, `TRACY_NO_SYS_TRACE` | `1`: the TT library's profiler client (Tracy) binds its TCP listener to the loopback and does not sample the process |
| `TT_METAL_CACHE` | `build/tt/tt-cache` (the kernels the runtime compiles) |
| `TT_METAL_INSPECTOR`, `TT_METAL_INSPECTOR_RPC` | `0`: no inspector files, no inspector server |
| `TMPDIR` | `out/bk_tt_runtime/tmp` |
| `TT_METAL_PROFILER_DIR`, `TT_METAL_LOGS_PATH` | `run`: `out/bk_tt_runtime/runs/<pid>/tt_profiler` and `.../logs`, which the runner moves to `<out>/tt_profiler` when the run ends well and removes when it fails; other commands: `out/bk_tt_runtime/profiler` and `.../logs` |
| `TT_LOGGER_FILE` | `out/bk_tt_runtime/logs/tt_metal.log`, for every command: the TT library's own log of the last command that logged (it starts while the device is being opened, so it is not under `--out`, where a run whose device cannot be opened writes nothing) |
| `TT_METAL_SHM_TRACKING_DISABLED` | `1`: no segment in `/dev/shm` for tt-smi's view of the card's memory |
| `OMPI_MCA_btl`, `OMPI_MCA_shmem`, `HWLOC_COMPONENTS` | `self`, `mmap`, `-gl,-opencl`: MPI, which the TT library starts when it opens the device, opens no TCP listener, writes nothing to `/dev/shm` and loads no GPU driver |
| `TT_METAL_RUNTIME_ROOT` | the configured checkout, when it is not set |

The profiler client also announces itself on the local network, and this build has no run-time switch for that (it is
a compile-time one): every `bk_tt` command that loads the TT library sends 26-byte UDP datagrams to 255.255.255.255,
port 8086 (Tracy's discovery broadcast: its version, its port, its protocol number, the process id, the seconds since it
started and the program name `bk_tt`), one when the client starts, about every 3 s while the process runs and one when
it ends (a short command may send only the last).

The card's user mode driver keeps files after a run, by design: a 1 GiB hugepage file in `/dev/hugepages-1G` (the
card's host memory) and its lock files `TT_UMD_LOCK.*` in `/dev/shm`. The harness leaves them alone. Before using the
card, `scripts/device_check.py tt` counts it busy when the driver's chip lock (`TT_UMD_LOCK.CHIP_IN_USE_0_PCIe`, which
the driver holds while a process has the card open) names a live holder of any user, when a process of this user has
`/dev/tenstorrent/*` open, or when more 1 GiB hugepages are in use than the driver's files hold; it reads the lock file
only.

The launcher refuses to start, before any TT library is loaded, when `TT_METAL_TDP_LIMIT_WATTS` is set (with it
the runtime changes the card's power limit until the chip is reset), when `TT_METAL_RUNTIME_ROOT` names another
directory than the configured checkout, and when the checkout has no `runtime/sfpi`.
`bk_tt describe [<op> --variant <v>]` prints what a variant's registration says about its device tensors (math
fidelity, formats, view, padding values: `backends/tt/op.h`), without the device; the tests read the formats from it.
`bk_tt info` opens the card and prints its architecture, current AI clock, grids, DRAM channels and sizes. Every run
but a stub's uses the card: each tensor in a DRAM buffer of its tiles (its registered format, view and padding value;
Float32, or Float16_b for `passthrough_bf16`, for the runner's own kinds; Int32 for the labels), with guard pages
before and after it (`backends/tt/buffer.h`). A kernel's host file builds its programs once (`backends/tt/op.h`,
`OpCtx`); every iteration restores and poisons the outputs from the host, enqueues the programs and waits for them,
and is timed by the device profiler (`tt_device_profiler`: the programs' kernel durations summed;
`backends/tt/iterations.h`). A kernel's run is refused before the device opens when a `TT_METAL_DPRINT*` or
`TT_METAL_WATCHER*` variable is set, and before its first launch when its programs times its launches exceed 1000 or a
compute kernel's math fidelity is not the registered one. What the TT runtime's compilers say (the firmware's, built as
the device opens on a cold cache, and the kernels') goes to `compile.log`, not to stderr: in the run's
`tt_profiler/logs/` (`out/bk_tt_runtime/profiler/logs/` for other commands). A build that fails ends the command with
exit 1 and one line, the compiler's first error (`the kernels did not build: <file>:<line>: error: <message>`, the file
relative to the kernel directory) and the path of `out/bk_tt_runtime/logs/compile.log`, which holds all the compilers
said. bk_tt's `timing.json` has neither `measure` nor `power_state`. After a build, `ctest --preset tt` runs its
start-up checks of the registry, the launcher's checks, the guard rules and the host layout's comparisons with
TT-Metalium's own tilize and bfloat16 conversions, without the device.

A TT kernel variant is registered in its host file (`backends/tt/op.h` has the details):

```cpp
BK_REGISTER_TT(op02_softmax_ce, rowmax, build,
               {.precision = "bf16", .deterministic = true, .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
                .format = tt::DataFormat::Float16_b, .formats = {{"t", tt::DataFormat::Int32}},
                .view = bk::tt::View::LastTwo, .padding = {{"x", -INFINITY}}});
```

| Field | Meaning | Default |
| --- | --- | --- |
| `.precision`, `.deterministic` | `.deterministic` as for the other backends; `.precision` is what `list` shows and must be `bf16` when any tensor is `Float16_b`, `fp32` otherwise (the tests of a variant listed otherwise fail). It is not the outputs' tolerance key: each output is judged with the table of its own format, `Float32` under `tt/fp32/det`, `Float16_b` under `tt/bf16/det` | required |
| `.math_fidelity` | `LoFi`, `HiFi2`, `HiFi3` or `HiFi4`, passed to the compute kernels' `ComputeConfig` | required (never `ComputeConfig`'s own default) |
| `.format` | the device format of the float32 tensors: `Float32` or `Float16_b` (the harness rounds `Float16_b` inputs to bfloat16 and recomputes the reference from them) | required |
| `.formats` | a tensor's own format: `Float32` or `Float16_b`, `Int32` for an int32 tensor | none; an int32 tensor is `Int32` |
| `.view` | how a tensor is cut into 32x32 tiles: `LastTwo` (a batch of matrices, its last two dimensions) or `Flat` (one matrix, the leading dimensions folded into the rows) | `LastTwo` |
| `.padding` | the value of a tensor's padding elements, exact in its format (`-inf` and `inf` included, NaN not) | 0 |

With `LastTwo` a (B, 30, 24, 24) tensor takes one tile per (n, c) plane, padded from 24 x 24 to 32 x 32 (3000 tiles for
B = 100); with `Flat` it is the matrix (B·720, 24) padded to 32 columns, so a tile holds 32 consecutive image rows and
planes share tiles (2250 tiles). A padding value matters where a kernel reads the padding: a row maximum over
op02_softmax_ce's x (B, 10) reads 22 padding columns per row, which must be `-inf`, not 0, for rows of negative
logits. A registration that breaks these rules stops the runner at start-up (exit 1, one line per registration);
what needs a case (a tensor the case lacks, a format that does not fit its dtype, a padding name that is not an input,
a precision the case's formats contradict) ends a run before the device. A `Float32` tensor is computed in float32 only
when the compute kernel's `ComputeConfig` has `fp32_dest_acc_en = true` and `UnpackToDestFp32` in `unpack_to_dest_mode`
for its circular buffer; without them its operands lose significand bits (`backends/tt/op.h`, "A Float32 tensor
computed in float32").

A timed run of `bk_cuda` or `bk_vk` records the card's state in `timing.json` (`power_state`, read through NVML,
which the driver provides; `common/include/bk/power_state.h`): the pstate and the memory and SM clocks of the sample
before the first timed launch and of the one after the last, whether each sample was taken late enough to show the state
since the run began (a second after the runner began reading), and the lowest and highest clocks over the samples that
were. `comparable` is true when every sample at the timed launches was and had at least 0.97 of the card's maximum
memory clock, the state a CUDA process sits in. It certifies the memory clock, not the core clock: a kernel bound by
arithmetic can still take different times on two comparable backends. Nor does it rule out a short drop: NVML's readings
refresh only about every half second, so a drop to a lower state that lasts less than one refresh, between samples or
within one, is not seen, and such a run can still be recorded comparable. It qualifies the times; no test verdict
depends on it.

`bk_cuda run ... --measure` and `bk_vk run ... --measure` turn on measurement mode, which `timing.json` records as
`measure` with what the mode did in `power_state`: before the first timed launch a lead-in of up to 6 s until a fresh
sample shows that state (`bk_cuda`: a time-based warm-up, more launches of the op itself; `bk_vk`: copies of its own on
a second queue, which it also keeps up between its launches), all outside the timed interval, so a measured run takes
longer: about 1 s for `bk_cuda`, 3 to 5 s for `bk_vk`. A measured run also records the processes on the card before its
first timed launch and after its last (`processes_before`, `processes_after`: each one's name, type and memory, the
runner's own left out). It is not comparable for any of three things: a memory clock below 0.97 of the maximum at a
timed launch, a timed sample not observed, or a process on the card besides the baseline, `Xorg` and `gnome-shell` as
graphics (`processes_reason` names it, or says why a list could not be read). That baseline is narrower than the display
family a correctness run may share the card with ("Device commands", below). On a run that times nothing (`passthrough`,
`passthrough_bf16`, `zeros`, any kind under `--selftest skip-op`) `--measure` is accepted and does nothing: its
`timing.json` has no `measure`. Without it (the default, and every correctness run of the tests) the runners do only the
launches asked for, and since their first samples then come within a second of the start, such runs are mostly not
comparable. `scripts/timer_check.py` runs in measurement mode and shows the state, with the core clocks and the
processes on the card, beside each figure; given two backends it compares them only on the large performance case `n4x`,
measuring the pair in both orders (six runs: A n1x, A n4x, B n4x, B n1x, B n4x, A n4x), and shows both ratios, never
their mean, marking the order line when they are more than 5 % apart. The large performance case is the one name
`LARGE_CASE` in `scripts/timer_check.py` (`n4x`), not a list; comparing on another case changes that name and the runs
the script makes (`schedule`, `prepare_backend`, `prepare_own`).

## Device commands

Every command that uses the RTX 3090 or the Tenstorrent card (a test session with a hardware runner, a runner's `run`
or `info`, `scripts/timer_check.py`, `scripts/profile_cuda.sh`, `scripts/profile_tt.py`) is started through
`scripts/with_device.py`. Commands that open no device are started as they are: `ctest --preset cuda`, `vulkan` and
`tt` (the runners' `list`, `bk_tt describe`, the check programs, the SPIR-V tools, one compile; none of their processes
opens a device file), the CPU-only checks (below), `scripts/sass_dump.sh`, `scripts/tt_disasm.sh` and
`scripts/timing_table.py`. The wrapper runs the read-only check of `scripts/device_check.py` for the backends named
(comma-separated) and starts the command only when every one is available; otherwise it prints the check and exits 75
without starting it. It decides by itself, not through a shell's `&&` or a pipe, and the command's exit status is its
own:

```bash
uv run python scripts/with_device.py cuda -- uv run pytest --backends=cuda
uv run python scripts/with_device.py cuda,vk,tt -- uv run pytest     # the default backends use every device
uv run python scripts/with_device.py vk --wait 30 -- uv run python scripts/timer_check.py vk
```

The command goes after `--`: it is the only command checked. A pipeline around the wrapper loses its verdict: in
`with_device.py … | head && cmd` the shell reads `head`'s status, so `cmd` runs even when the wrapper exited 75. A
command chained after the wrapper is not a checked command: in `with_device.py … && cmd` the shell stops at 75, but
after a check that passed `cmd` starts once the wrapper's command has ended, with no check of its own.
`--wait MINUTES` checks again every 30 s (`--poll`) until the devices are free or the time has passed. For these runs
the RTX 3090 is free when the only processes on it are the desktop's, the display family `Xorg`, `gnome-shell` and
`rustdesk` (graphics or compute; matched on the executable's name), and the p150a when its chip lock is free and no
handle or extra hugepage is in use ("Build", above). Two limits: a command that opens a backend not named is not checked
for it, and the wrapper holds no lock, so two invocations started together can both pass (the check is of that moment).
A test session also checks once, just before its first runner starts, and stops (exit 2) when a device is not available;
`scripts/timer_check.py` checks again before each of its runs, minutes apart, and is itself started through the wrapper
like every device command.

## Analysis scripts

`scripts/sass_dump.sh [--build-dir DIR] [NAME]` prints the machine code (SASS) of `bk_cuda`'s kernels with
`cuobjdump -sass`, each from its `Function :` line, only those whose name contains `NAME` when it is given; it reads
the program only and opens no device. `scripts/profile_cuda.sh` profiles one kernel run of `bk_cuda`
(`--warmup 0 --iters 1`, every kernel the run launches) under Nsight Compute, a device command:

```bash
uv run python scripts/with_device.py cuda --wait 30 -- scripts/profile_cuda.sh op00_saxpy naive cases/op00_saxpy/n1x
```

By default it runs `ncu --clock-control none` ("Don't lock clocks"), which changes no clock setting; ncu's own
default, `base`, locks the GPU clocks while it profiles. `--clock-control base` passes that instead: it is the user's
choice, and it changes the GPU's clock state for the run. Any other value is a usage error (exit 2), ncu's `reset`
("Reset GPU clocks and exit") included, since it is not a profiling mode. The script prints the value used, and for
`base` a line saying that ncu changes the GPU's clock state for this run. The report, the run's output,
ncu's log and its temporary files go to `out/profile_cuda/<op>/<variant>/<case>/`; the run's `timing.json` is taken
under ncu's kernel replay and is not a time to compare.

`uv run python scripts/profile_tt.py [--build-dir DIR] [--out-dir DIR] [--warmup N] [--iters N] OP VARIANT CASE_DIR`
makes one timed run of a `bk_tt` kernel variant (the runner's 10 warm-up and 100 timed launches by default) and
summarises the device profiler's record of it, a device command:

```bash
uv run python scripts/with_device.py tt --wait 30 -- uv run python scripts/profile_tt.py op00_saxpy naive cases/op00_saxpy/n1x
```

It checks the card again right before its run, and runs a variant with `Float16_b` inputs on the derived case of
`CASE_DIR` (`ref/bf16_case.py`), as the tests do. It prints the case run, the chip frequency (`CHIP_FREQ[MHz]` of the
profiler's log), for each program (the record's `GLOBAL CALL COUNT`) its warm-up and timed launches and the min /
median / max over the timed ones of its `DEVICE KERNEL DURATION [ns]` and of each RISC's own column, and whether each
timed launch's sum over the programs, divided by 1e6, is exactly its value in the run's `timing.json` `iters_ms`, the
TT device time (exit 1 when one is not). The run's output, its profiler record (`run/tt_profiler/.logs/`), what `bk_tt`
printed and the derived case go to `out/profile_tt/<op>/<variant>/<case>/`, a directory the script marks as its own,
as `profile_cuda.sh` does. `bk_tt` has no measurement mode, and the run is one made to read the record, not a time to
compare.

`scripts/tt_disasm.sh [--build-dir DIR] KERNEL` prints the machine code of a TT compute kernel on its three TRISC
processors (trisc0 unpacks, trisc1 does the math, trisc2 packs), `KERNEL` being the stem of its source file
(`op00_saxpy_naive`): each `trisc<N>.elf.xip.elf` of the kernel in the build's kernel cache
(`build/tt/tt-cache/tt-metal-cache<build key>/kernels/<KERNEL>/<kernel hash>/trisc<N>/`, the ELF as the TT runtime
loads it onto the core), disassembled by `riscv-tt-elf-objdump -d` of the SFPI toolchain in the TT-Metalium root
`bk_tt` uses, which decodes the Tensix and SFPU instructions. It reads files only and opens no device. A kernel is
compiled the first time a run uses it, so on a fresh build run `scripts/profile_tt.py` (or the tests) first; the
kernels compile into `build/tt/tt-cache`, never into the TT runtime's default cache in the home directory.

`uv run python scripts/timing_table.py [DIR]` gathers every `timing.json` under `DIR` (default `out/`) into one table
separated by tabs, one row per file as it is recorded: no run is left out, no time is rounded or averaged, `measure`
and `comparable` are shown as written (`-` when the file has none), and no figure compares two runs; backends are
compared only by `scripts/timer_check.py`. It reads files only and exits 1 when one cannot be read (its row says why).

## Adding an op variant

A variant is one (op, variant) pair: the op one of `common/include/bk/ops.def` (the backends it runs on are listed
there), the variant a name of letters, digits and `_`. Its files' names begin with `<op>_<variant>`
(`op00_saxpy_naive`; the naming rule is `CONTEXT.md` §3's), one set per variant, in the backend's `kernels/`,
`shaders/` and `host/` directories; `op00_saxpy` `naive` is the worked example on every backend. A host file
registers the variant with one macro. The macro rejects an op or variant that is not a name at compile time; the
runner checks every registration when it starts (exit 1, naming each problem: an op not of its backend in `ops.def`,
a variant named `stub`, `passthrough`, `passthrough_bf16` or `zeros`, a pair registered twice, a missing field). For
CUDA and Vulkan `.precision` and `.deterministic` are the tolerance key of the outputs (`tests/tolerances.py`): the
tables are `fp32` with `det` or `nondet`, and a key without a table fails the variant's tests. For TT `.precision` is
what `list` shows (`bf16` when any tensor of the variant is `Float16_b`, else `fp32`; `bk_tt` refuses another value
and the tests fail the variant), and each output is judged with the table of its own format under the registered
determinism, which has a table for `det` only. The build compiles every `.cu` directly in CUDA's `kernels/` and
`host/`, every `.comp` directly in Vulkan's `shaders/` and `.cpp` in its `host/`, and every `.cpp` directly in TT's
`host/`, and does not check their names; another source file there (another extension, or in a subdirectory) stops
the configure step. The directories are searched again at every build, so a new file needs no CMake change.

### CUDA

- `backends/cuda/kernels/op00_saxpy_naive.cu`: the kernel, `__global__ void op00_saxpy_naive(int n, float a, const
  float* x, float* y)`.
- `backends/cuda/host/op00_saxpy_naive.cu`: declares the kernel, launches it on `c.stream()` (grid, block, shared
  memory: `backends/cuda/op.h` says what a launch may contain) and registers it:

  ```cpp
  BK_REGISTER_CUDA(op00_saxpy, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
  ```

  Required: `.launch`, `.precision`, `.deterministic`; `.prepare` (once, before the iterations, untimed: the place
  for `alloc`) is optional. Every `.cu` directly in `kernels/` and `host/` is compiled into `bk_cuda`:
  `cmake --build --preset cuda`, then `build/cuda/bin/bk_cuda list` shows the pair (no device).

### Vulkan

- `backends/vulkan/shaders/op00_saxpy_naive.comp`: the compute shader, compiled by `glslc` to
  `build/vulkan/backends/vulkan/shaders/op00_saxpy_naive.spv`. Its element counts come from push constants: a
  runtime array's `length()` includes the guard after the tensor.
- `backends/vulkan/host/op00_saxpy_naive.cpp`: the run function (pipeline by the shader's stem, descriptor set,
  push constants, dispatches, barriers, submissions: `backends/vulkan/op.h`) and the registration:

  ```cpp
  BK_REGISTER_VK(op00_saxpy, naive, run, {.precision = "fp32", .deterministic = true});
  ```

  Required: the run function, `.precision`, `.deterministic`. Every `.comp` directly in `shaders/` and every `.cpp`
  directly in `host/` is built: `cmake --build --preset vulkan`, then `build/vulkan/bin/bk_vk list`.

### Tenstorrent

- `backends/tt/kernels/compute/op00_saxpy_naive.cpp`: the compute kernel;
  `backends/tt/kernels/dataflow/op00_saxpy_naive_read.cpp` and `op00_saxpy_naive_write.cpp`: the data movement
  kernels. CMake does not compile these: the TT runtime compiles them when a run builds its programs (the first run
  that uses one), from the paths the host file gives (`c.kernel_path("compute/op00_saxpy_naive.cpp")`).
- `backends/tt/host/op00_saxpy_naive.cpp`: the build function (circular buffers, cores, kernels, runtime arguments,
  programs: `backends/tt/op.h`) and the registration:

  ```cpp
  BK_REGISTER_TT(op00_saxpy, naive, build,
                 {.precision = "bf16",
                  .deterministic = true,
                  .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                  .format = tt::DataFormat::Float16_b});
  ```

  Required: the build function, `.precision`, `.deterministic`, `.math_fidelity`, `.format`; optional `.formats`,
  `.view`, `.padding` (the table under "Build" above; `backends/tt/op.h` has every check). There is no tolerance key
  for a nondeterministic TT variant yet: one registered `.deterministic = false` fails its tests. Every `.cpp`
  directly in `host/` is built into the runner library: `cmake --build --preset tt`, then `build/tt/bin/bk_tt list`
  and `build/tt/bin/bk_tt describe op00_saxpy --variant naive` (no device).

### Testing, measuring, machine code

The runner tests run every listed variant on every case of its op; `-k` selects one by its id,
`<backend>/<op>/<variant>/<case>`. They use the device, so they go through the wrapper:

```bash
uv run python scripts/with_device.py cuda -- uv run pytest --backends=cuda tests/test_runner_case.py -k "cuda/op00_saxpy/naive/"
uv run python scripts/with_device.py tt -- uv run pytest --backends=tt tests/test_runner_case.py -k "tt/op00_saxpy/naive/"
```

A TT variant with a `Float16_b` input runs on the derived case the tests make under `out/bf16_cases/` (its inputs
rounded to bfloat16 once, the reference recomputed from them: `ref/bf16_case.py`). For a direct run outside the tests,
`uv run python -m ref.bf16_case cases/<op>/<case> --out <dir> --describe <file>` makes that case from the output of
`bk_tt describe <op> --variant <v>` saved in `<file>`, and prints the case directory to run. The summary of a session
shows, per output judged, the largest error against its limit ("kernel outputs") and, for a TT kernel, the must-fail
computations its formats' limits do not catch (`docs/harness-limits.md`). A whole session on every backend:
`uv run python scripts/with_device.py cuda,vk,tt -- uv run pytest`.

Times: a run with `--measure` (`bk_cuda`, `bk_vk`; `bk_tt` has no measurement mode), its `timing.json` gathered by
`scripts/timing_table.py`:

```bash
uv run python scripts/with_device.py cuda -- build/cuda/bin/bk_cuda run op00_saxpy --variant naive --case cases/op00_saxpy/n4x --out out/runs/cuda --measure
uv run python scripts/timing_table.py out/runs
```

`scripts/timer_check.py` times `op00_saxpy naive` only (the timer check and the two-backend comparison), not another
variant. Profiles: `scripts/profile_cuda.sh OP VARIANT CASE_DIR` and `scripts/profile_tt.py OP VARIANT CASE_DIR`
(above); there is no profiling script for Vulkan. Machine code: `scripts/sass_dump.sh NAME` (the CUDA kernels whose
name contains `NAME`), `scripts/tt_disasm.sh KERNEL` (a compute kernel by its file's stem, after a run has compiled
it); for Vulkan, `spirv-dis build/vulkan/backends/vulkan/shaders/<shader>.spv` shows the SPIR-V the build made (the
`ctest --preset vulkan` checks use the SDK's `spirv-dis`), and no script here shows the machine code the driver
compiles from it.

## CPU-only checks

```bash
uv sync --locked
uv run python -m ref.dump --batch 100 --batch 128   # writes cases/
uv run pytest --backends=fake
```

By default `pytest` tests the runners `cuda,vk,tt` and a missing runner is a failure; `--backends=fake` uses the
NumPy fake runner (`tests/fake_runner.py`) instead. Without a GPU or the Tenstorrent card, run
`uv run pytest --backends=fake`: the failure of a missing runner names this command.

Before pushing, stage the changes and run `scripts/check_public.sh` (machine paths, user and host names, tokens);
it is a local check and not part of CI.

## Layout

```text
basic-kernels/
├── CONTEXT.md                # project context: descriptions kept current, rules changed only with the owner's consent
├── README.md
├── README.ko.md              # Korean translation of README.md
├── THIRD_PARTY_NOTICES.md    # notices for copied third-party code
├── CMakeLists.txt            # options: BK_CUDA, BK_VULKAN, BK_TT (all OFF by default)
├── CMakePresets.json         # presets: ref-only, cuda, vulkan, tt, all
├── pyproject.toml            # uv env for ref/ and tests/
├── .gitignore  .clang-format  .editorconfig
├── .github/workflows/ref.yml # CPU-only reference and harness checks
├── cmake/                    # glslc rule, TT-Metalium lookup
├── third_party/cnpy/         # .npy read/write for C++ (vendored, MIT)
├── dataset/                  # MNIST .gz, fetched by scripts/fetch_mnist.sh (gitignored)
├── ref/
│   ├── dlfs/                 # copied from the book repo common/, provenance header
│   ├── model.py              # SimpleConvNet + ChannelBatchNorm after Conv1
│   ├── gradcheck.py          # numerical vs analytic backward, float64
│   ├── crosscheck_torch.py   # independent oracle, float64
│   ├── provisional.py        # limits of the reference-side checks (provisional)
│   ├── case_spec.py          # op -> list of cases (shapes, params), batch as argument
│   └── dump.py               # fixed seed -> cases/
├── cases/                    # generated, gitignored
├── out/                      # runner outputs, gitignored
├── common/include/bk/        # tensor.h, npy_io.h, case.h, timer.h, cli.h, registry.h, power_state.h
├── backends/
│   ├── cuda/   {kernels/, host/, runner.cu}              # -> bk_cuda
│   ├── vulkan/ {vk/, shaders/, host/, checks/, runner.cpp, busy.cpp}  # -> bk_vk
│   └── tt/     {kernels/, host/, checks/, launcher.cpp, runner.cpp, iterations.cpp, buffer.cpp, ...}  # -> bk_tt
├── bench/                    # microbenchmarks: cuda/, vulkan/, tt/
├── docs/                     # harness-limits.md: what the harness does not catch; backlog.md: work not done
├── tests/                    # conftest.py, tolerances.py, compare.py, test_*.py
├── notes/                    # per-op logs
└── scripts/
```

op04 CUDA starts from v4g2b in the author's cuda-kernels repository, commit 1a6ffdccacc89d811663a9493e8a0ecc7a21f099. Not vendored.

Division of roles: the harness is agent-built and human-verified; the kernels are hand-written.

Per-op kernels and launch settings (the per-op files in `kernels/`, `shaders/` and `host/`), the microbenchmarks in
`bench/`, and the logs in `notes/` are written by hand. Everything else is the verification and timing harness;
`op00_saxpy` is its end-to-end example op on every backend.
