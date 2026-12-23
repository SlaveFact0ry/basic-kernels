# Analysis scripts

English | [한국어](analysis-scripts.ko.md)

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
