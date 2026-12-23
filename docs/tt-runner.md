# The Tenstorrent runner

English | [한국어](tt-runner.ko.md)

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
