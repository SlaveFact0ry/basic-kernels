# What the harness does not catch

The harness judges a kernel by its outputs on the dumped cases, by the guard regions around its buffers, by the
inputs it must leave alone and by the determinism it registers, and it times the kernel on the device. This document
lists, for someone who writes a kernel or checks one, what each of those leaves open. Each item names its basis: the
test that pins the behaviour (`file::test`) or the file and symbol that define it.

The tests named below that run a runner on a device (`tests/test_runner_iterations.py`, `tests/test_tt_device.py`)
pin the behaviour in a session that includes that backend (`--backends=cuda`, `vk` or `tt`). With
`--backends=fake` they are collected but run no device: the fake runner has no iteration path, and the TT tests are
skipped for any other backend.

## 1. Out-of-range access

Every buffer a kernel can reach (each input, each output, each scratch buffer) has a guard region before and after it.
Each guard holds the buffer's own NaN marker. A read in a guard reads NaN, which a computation carries into an output,
where the comparison fails it as not finite. A write in a guard changes the marker, and the runner's check of the
guards after every launch ends the run with exit 1.

| Backend | Guard | Caught | Not caught | Basis |
| --- | --- | --- | --- | --- |
| CUDA | 4096 elements before and after each buffer; the kernel gets the first element's address | a write up to 4096 elements before the start or after the end (exit 1, after the launch); a read there, when its NaN reaches an output | an access farther out: it lands in another allocation, where a write may change another buffer or nothing that is checked, or in none, and then the device reports an illegal address (exit 1) | `common/include/bk/guard.h` (`kGuardElements`); `backends/cuda/op.h` (`Tensor`); `tests/test_runner_iterations.py::test_a_write_out_of_range_ends_the_run_by_the_guard`, `::test_a_read_out_of_range_fails_the_comparison_as_not_finite`, `::test_saxpy_without_its_bound_check_ends_the_run_by_the_guard` |
| Vulkan | 4096 elements before and after each buffer; a descriptor binds from the tensor's first element to the end of the guard after it | a store up to 4096 elements past the end (exit 1); a load there reads NaN | any access before the first element, beyond the guard after the end, or whose index wraps around: it is outside the descriptor's range; with NVIDIA driver 580.196.11 a store there is dropped and a load reads 0, which no guard sees; by the Vulkan specification it is undefined. A runtime array's `length()` counts the guard too | `backends/vulkan/run_buffers.h` (`GuardedBuffer`); `backends/vulkan/op.h` (`Tensor`); `tests/test_runner_iterations.py::test_a_write_out_of_range_ends_the_run_by_the_guard`, `NOT_ON_VK` (the before-the-start variants are skipped for `bk_vk` with this reason) |
| Tenstorrent | 8 pages (8192 elements) before and after each buffer's tiles, in DRAM pages interleaved over the banks; the guard before the start is reached by a page index that wraps below 0 | a write in the guard pages (exit 1); a read there reads NaN (a bfloat16 NaN for `Float16_b`) | a write into a tile's padding elements of an output (dropped when the output is downloaded); an access more than 8 pages away (another buffer or none); an access within a page at an offset past its end (it lands in the page B pages further on in the same bank, B the DRAM banks: 8 on a p150a); a write farther out that lands in a neighbouring buffer's guard is caught, but reported under that buffer's name | `backends/tt/buffer.h`; `backends/tt/op.h` (`Tensor`, "Out of range"); `tests/test_runner_iterations.py::test_a_write_out_of_range_ends_the_run_by_the_guard` (`TT_GUARD_WRITES`) |

On every backend:

- A write of the marker's own bits into a guard leaves it unchanged and is not caught. Basis:
  `common/include/bk/guard.h` (header comment, "Not caught").
- A read out of range is caught only through a wrong output: a read in a guard whose NaN the kernel drops
  (`fmaxf(x, 0)` and `x > 0 ? x : 0` give 0 for a NaN `x`) is not caught, nor is a read farther out than the guard.
  Basis: `common/include/bk/guard.h` (header comment).
- A transfer of the runner or of a Vulkan host file (`Cmd::fill`, `Cmd::copy`) that reaches past the payload changes a
  guard and is caught. Basis: `backends/vulkan/run_buffers.h`.
- A write into an input is not a guard's to find; the input check finds it (section 2). Basis:
  `common/include/bk/guard.h`.

## 2. Inputs overwritten, scratch buffers left as they are

After the last launch the runner downloads every input that is not in place and compares it byte for byte with the
values it uploaded; a difference ends the run with exit 1, naming the input and its first changed element. On
Tenstorrent the comparison covers the input's tiles with their padding.

- A store that a later store puts back before the run ends is not detected: the check compares the state after the
  last launch only. Inputs are not restored between launches, so every later launch reads the changed values.
  Basis: `common/include/bk/driver.h` ("The check of the inputs");
  `tests/test_runner_iterations.py::test_without_a_store_at_the_end_the_run_passes` (variant `input_store_and_back`
  passes).
- An in-place tensor (a name in both the manifest's inputs and expected outputs: saxpy's `y`, Adam's `p`, `m`, `v`) is
  written on purpose and is not checked as an input; its output comparison judges it. Basis:
  `tests/test_runner_iterations.py::test_a_store_into_an_in_place_tensor_is_not_an_input_overwrite`.
- A store is caught in every launch, in one launch alone, in a run of a single launch (where no determinism check
  can see it), and in `prepare` alone (CUDA and Vulkan; a TT build runs nothing on the device); `+0.0` made `-0.0` is a
  store too (bytes, not values, are compared). Basis:
  `tests/test_runner_iterations.py::test_a_store_into_an_input_ends_the_run`.
- Tenstorrent: a store into an input's padding is caught; a store into an output's padding is not (section 1).
  Basis: `tests/test_tt_device.py::test_a_store_into_an_inputs_padding_ends_the_run`.
- An input of no elements has nothing to compare. Basis:
  `tests/test_runner_iterations.py::test_an_input_of_no_elements_has_nothing_to_compare`.
- A scratch buffer (`alloc`) is zero-filled when it is created and then left as the op leaves it: no restore, no
  poison, on every backend. A kernel that reads scratch it has not written in that launch sees what was left there:
  zeros, or what CUDA's `prepare` wrote, at the first run of the op body (on Vulkan the priming run, itself a run of
  the op body), and what the previous run left after that. Nothing flags it unless an output changes: a variant
  registered deterministic then fails (section 7). Basis: `backends/cuda/op.h`, `backends/vulkan/op.h`,
  `backends/tt/op.h` (`OpCtx::alloc`).

## 3. Wrong computations the tolerances do not catch

`tests/fp32_candidates.py` holds, per op, correct float32 computations (must pass) and plausible wrong ones (must
fail). The candidate test runs every one of them on every dumped case at seed 0 under each table with a derivation and
requires the must-pass ones to pass and the must-fail ones to fail. Basis:
`tests/test_tolerances.py::test_candidates_under_the_table`.

Under `FP32` and `TT_FP32` every must-fail computation fails. Under `TT_BF16` (the key `("tt", "bf16", "det")`), 40
combinations of op, case label and computation are not caught, because the table is derived from a model in which
every tensor is `Float16_b` and the change each makes is below one bfloat16 rounding of the output:

| Op | Combinations | Computations | Strict xfails (seed-0 cases) |
| --- | --- | --- | --- |
| `op01_adam` | 31 (case labels W1, b1, gamma1, beta1, W2, b2, W3, b3) | eps inside the square root; no bias correction; p updated with the old m; eps 1e-8; p updated with the old v (W2); textbook bias correction (b3) | 28 |
| `op03_bn_fwd` | 5 | unbiased variance (benign, stress); epsilon 1e-5 (stress); epsilon 0 (stress); one-pass variance with pairwise sums (stress) | 10 |
| `op03_bn_bwd` | 4 | mean term dropped (benign, stress); variance term dropped (stress); statistics treated as constants (stress) | 6 |

- Each combination is pinned in `UNCAUGHT` with its ratio and its mechanism, and is a strict xfail of the candidate
  test in each case where seed 0 does not catch it: 44 xfails. If one starts to be caught, its XPASS fails the run, so
  the list stays exact. Four combinations are not caught at some seeds but caught at seed 0, so they have no xfail.
  Basis: `tests/test_tolerances.py` (`UNCAUGHT`), `::test_uncaught_is_the_pinned_measurement`.
- The list over seeds 0 to 4 and B = 100 and 128: the section "Must-fail computations not caught" of
  `tests/tt_bf16_candidates_tolerances.md`, the output of
  `uv run python -m tests.fp32_candidates --tt-bf16 --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`.
  Basis: `tests/test_tolerances.py::test_uncaught_is_the_pinned_measurement`.
- The all-`Float16_b` model is the worst case. For Adam it is not the configuration in use: the TT Adam keeps `p`,
  `m`, `v` in `Float32` (decided by the repository owner); those outputs are judged with `TT_FP32`, where every
  must-fail Adam computation is caught, with `g` in `Float16_b` or in `Float32`. Basis:
  `tests/test_tt_formats.py::test_the_section_lists_what_the_registered_formats_do_not_catch`;
  `tests/test_tolerances.py` (comment above `UNCAUGHT`).
- BatchNorm: the 9 combinations are not caught in the all-`Float16_b` model. A BatchNorm variant's registered
  formats decide what applies to it: an output registered `Float32` is judged with `TT_FP32`, and with every tensor
  `Float32` the model is FP32's, under which every must-fail computation fails. Basis: `tests/tolerances.py`
  (`TT_FP32`); `tests/test_tolerances.py::test_candidates_under_the_table`; `::test_uncaught_is_the_pinned_measurement`
  (the 9 combinations).
- What a variant's own formats leave uncaught, per kernel judged in a session: the test summary section "tt kernels:
  the must-fail computations their registered formats' limits do not catch", one line per computation and case label
  with its ratio and instances, or `uncaught: none`. The same list for any formats, without a device:
  `uv run python -m tests.fp32_candidates --formats <format> [--formats <tensor>=<format> ...] --op <op> --seed 0
  --seed 1 --seed 2 --seed 3 --seed 4`. Basis: `tests/conftest.py` (`_tt_uncaught_section`);
  `tests/test_tt_formats.py::test_the_section_lists_what_the_registered_formats_do_not_catch`,
  `::test_a_judged_kernel_with_nothing_uncaught_gets_the_line_that_says_so`.
- Every one of these lists is as wide as the catalogue of wrong computations in `tests/fp32_candidates.py`; a wrong
  computation that is not in it is not measured. Basis: `tests/fp32_candidates.py` (module docstring).

## 4. What overrides and registered formats admit

- A per-variant override (`OVERRIDES` in `tests/tolerances.py`) replaces the table's entry for one variant's output, for
  a correct but less accurate algorithm. It may admit computations the table rejects. They are listed, not failed:
  under each override the test summary section "tolerance overrides" prints `admits (<role>): <computation> on <case>
  (<output>, ratio r)` for every computation of `tests/fp32_candidates.py` whose output the table's entry rejects and
  the override accepts. An override must still pass every must-pass computation and the wrong-answer tests. There is
  no override today. Basis: `tests/tolerances.py` ("Revision rule", `OVERRIDES`);
  `tests/test_tolerances.py::test_what_an_override_admits`, `::test_corrupted_output_fails_under_every_override`.
- On Tenstorrent each output is judged with the table of its own registered format: `Float32` under `TT_FP32`,
  `Float16_b` under `TT_BF16`, whatever the variant's other tensors and the precision it lists. Registering an output
  `Float16_b` therefore admits what `TT_BF16`'s limits do not catch for those formats (section 3 lists the
  all-`Float16_b` case; the test summary lists it per kernel).
  Basis: `tests/tolerances.py` (`tt_precision`);
  `tests/test_tt_formats.py::test_each_output_is_judged_with_the_table_of_its_format`.
- A `Float16_b` input is rounded to bfloat16 once by the harness and the reference is recomputed from the rounded
  inputs; the kernel is judged against that reference, not against the case's own. How far the rounding moves the
  reference is reported ("bfloat16 inputs" in the summary), not judged. Basis: `ref/bf16_case.py` (module docstring);
  `tests/conftest.py` (outcome table, "kernel").

## 5. The dump check's limit

Every test session that has cases and is not `--collect-only` first checks the cases directory as
`uv run python -m ref.dump --check` does: the manifests against `ref/case_spec.py`, the files and their headers,
finite values, no all-zero output, the in-place rules, and each fp32 expected file against its fp64 file within the
bound of `ref/fp32_bounds.py` (bit for bit for the exact ops). There is no check under `--collect-only`, nor when the
cases directory is missing, is not a directory or is empty: a line says so, and the tests that read the cases fail.
Basis: `ref/dump_check.py` (module docstring, rules `fp32-exact`, `fp32-bound`); `tests/conftest.py` (docstring,
step 0); `tests/test_runner_case.py::test_no_dump_check_without_cases_or_under_collect_only`.

- It bounds values; it does not compare bits. A change of an fp32 expected file within its bound passes the check and
  every test (a change of two ulps in one element of `op03_bn_fwd/benign_b128/out.f32.npy` passes both). Only a byte
  comparison of the cases directory with a fresh dump sees such a change, and nothing runs one automatically: the CI
  workflow's determinism step compares two dumps it makes itself. Basis: `tests/conftest.py` (docstring, "Known
  limits"); `tests/test_dump.py::test_bounds_are_as_tight_as_stated` (an element moved to 0.5 times its bound passes
  the check).
- It sees the directory as it is when the session starts, not a change made during the session. Basis:
  `tests/conftest.py` (docstring, "Known limits").

## 6. What the device time and the host wall time enclose

`timing.json` holds, per timed launch, the device time in `iters_ms`, their median in `median_ms`, and the median of
the host wall-clock time of the same launches in `host_wall_ms`. On every backend both leave out the reset before each
launch (in-place tensors restored, other outputs filled with NaN), the checks after each launch (guards, downloads,
determinism and envelopes), the input check at the end, the card-state samples, and what measurement mode adds.
Basis: `common/src/driver.cpp` (`iterate`);
`tests/test_runner_iterations.py::test_the_timed_interval_holds_neither_restore_nor_poison`,
`::test_the_checks_after_each_launch_are_outside_the_timer`,
`::test_nothing_of_the_runners_own_work_is_in_the_timed_interval`.

| Backend | Device time (`timer`) | Host wall time | Left out of the device time | Basis |
| --- | --- | --- | --- | --- |
| CUDA | `cudaEvent`: the interval between an event recorded on stream 0 just before the host file's `launch` and one just after it returns: every operation `launch` enqueues on `c.stream()`, with the gaps between them, so host work or waiting inside `launch` is timed as idle time | from just before the op body to its return: the event records, the host side of the launches, the launch error check and the wait for the second event | work on another stream, which the events may not enclose; `prepare` | `backends/cuda/op.h` (`Entry`, "What a launch may contain"); `backends/cuda/runner.cu` (`body`); `tests/test_runner_iterations.py::test_the_device_timer_encloses_the_launch`, `::test_the_device_time_covers_every_kernel_of_a_launch` |
| Vulkan | `vk_timestamp`: per submission, the interval between a timestamp at the start of its command buffer and one at its end, summed over the submissions of the host file's `run` | the whole `run` call: recording, submissions and waits | the time between submissions (the host waiting, recording, submitting); two submissions that run at once are both counted; the priming run before the iterations | `backends/vulkan/op.h` ("What is timed"); `tests/test_runner_iterations.py::test_the_device_timer_encloses_the_launch` |
| Tenstorrent | `tt_device_profiler`: the sum over the op body's programs of the device profiler's `DEVICE KERNEL DURATION [ns]` (per program, from its first kernel's start to its last kernel's end over every core) | enqueuing every program and waiting for all of them (`Finish`) | the dispatch of each program and the time between programs; the build of the programs and the compilation of the kernels; the reading of the profiler's record, which happens after the wall clock stops | `backends/tt/op.h` (`OpCtx::add_program`); `backends/tt/iterations.cpp` (`body`, `profiled_ms`); `tests/test_runner_iterations.py::test_the_device_time_covers_every_kernel_of_a_launch` |

- The CUDA device times come in steps: a run on the RTX 3090 with CUDA 12.4 showed most values on multiples of
  1.024 µs, about 7 % of `op00_saxpy`'s n1x kernel time. Basis: `scripts/timer_check.py` (module docstring).
- `comparable` (CUDA and Vulkan) certifies the memory clock and, in a run with `--measure`, the processes on the card:
  every sample at the timed launches counts and has at least 0.97 of the card's maximum memory clock, and no process
  besides graphics-only `Xorg` and `gnome-shell` was on the card before the first or after the last timed launch (a
  list that could not be read counts against it). It does not certify the core clock, so a kernel bound by arithmetic
  can take different times on two comparable backends. NVML's readings refresh about every half second, so a drop to
  a lower state shorter than one refresh can go unseen in a run recorded comparable. Without `--measure` (every
  correctness run) the first samples come too soon to count, and such runs are mostly not comparable. Basis:
  `common/include/bk/power_state.h` (header comment, `kMinMemClockRatio`, `kNvmlRefresh`, `kBaselineProcesses`);
  `common/src/power_state.cpp` (`power_record`);
  `tests/test_runner_iterations.py::test_a_timed_run_records_what_the_runner_did_on_the_card`.
- In measurement mode `bk_cuda` launches the op more often than `--warmup` + `--iters`: after the requested warm-up it
  adds warm-up launches until a counted sample shows the reference memory clock, or 6 s pass, and `power_state`'s
  `extra_warmup_launches` says how many. They are checked like the others; `bk_vk`'s lead-in is work of its own and
  adds no launch. Basis: `backends/cuda/op.h` ("What timing.json records of the card"); `common/include/bk/driver.h`
  ("Measurement mode");
  `tests/test_runner_iterations.py::test_the_launches_measurement_mode_adds_are_checked_like_the_others`.
- Core clocks are compared only by `scripts/timer_check.py`, which marks a pair whose core clocks differ by more than
  5 % (decided by the repository owner); the runners record them and nothing else judges them. Basis:
  `scripts/timer_check.py` (`CORE_CLOCK_TOLERANCE`, `core_difference`);
  `tests/test_timer_check.py::test_a_pair_whose_core_clocks_differ_by_more_than_5_percent_is_marked`.
- `bk_tt` has no measurement mode and records no card state: its `timing.json` has neither `measure`, `power_state`
  nor `comparable`, `bk_tt run --measure` is a usage error, and `scripts/timer_check.py` marks its figures not
  comparable. Basis: `tests/test_runner_cli.py::test_an_option_of_another_runner_exits_1`;
  `tests/test_timer_check.py::test_a_tt_pair_is_marked_not_comparable_and_without_clocks`.
- No output verdict depends on `comparable`, and the times are checked for their form only (finite, not negative,
  `median_ms` the median of `iters_ms`). Basis: `common/include/bk/power_state.h` (header comment);
  `tests/conftest.py` (docstring, `timing.json`).

## 7. Determinism

- A variant registered deterministic must give the same bits in every launch as in the first, warm-up launches
  included (exit 1 otherwise: `+0.0` against `-0.0` and NaNs of different payloads count). The check compares the
  launches of one run, from the same inputs; a run of one launch (`--warmup 0 --iters 1`) has nothing to compare, and a
  kernel whose result varies only rarely passes a run in which no launch varied. Basis: `common/include/bk/driver.h`
  ("The checks after every launch"); `tests/test_runner_iterations.py::test_a_deterministic_kernel_is_held_to_its_bits`.
- A variant registered nondeterministic is judged on its last output and on each element's minimum and maximum over
  every launch (`<name>.min.npy`, `<name>.max.npy`), with the same tolerance: every launch must be within it, nothing
  more. For CUDA and Vulkan the `nondet` keys name the same table as `det`; the summation orders an atomic kernel
  actually takes have not been measured for it. Basis: `tests/tolerances.py` (`PROVISIONAL`);
  `tests/test_runner_iterations.py::test_a_nondeterministic_kernel_out_of_the_bound_in_one_launch_fails`;
  `tests/test_runner_case.py::test_a_nondeterministic_kernel_is_judged_by_its_envelope_files`.
- Tenstorrent has no nondeterministic tolerance key: a TT variant registered `.deterministic = false` fails its tests.
  Basis: `backends/tt/op.h` (`.deterministic`); `tests/test_tolerances.py::test_lookup_has_no_default`.

## 8. The device check

- The check of `scripts/device_check.py`, which the wrapper `scripts/with_device.py` and a test session run, is of
  one moment: a process that takes the card after it is not seen. The wrapper holds no lock, so two invocations
  started together can both pass, and a command that opens a backend not named is not checked for it. A command
  chained after the wrapper (`with_device.py … && cmd`) starts with no check of its own, and a pipeline around the
  wrapper loses its verdict. Basis: `scripts/with_device.py` (docstring); `tests/conftest.py` (docstring, step 1);
  `tests/test_with_device.py::test_only_the_command_after_the_separator_is_checked`.
- A correctness run may share the RTX 3090 with the display family (`Xorg`, `gnome-shell`, `rustdesk`, of any type).
  The wrapper does not judge whether the card is idle enough for timing: a measured run records the processes on the
  card and is not comparable when one besides graphics-only `Xorg` and `gnome-shell` is there. Basis:
  `scripts/device_check.py` (`DISPLAY_FAMILY`); `common/include/bk/power_state.h` (`kBaselineProcesses`);
  `tests/test_with_device.py::test_the_display_family_of_any_type_lets_a_correctness_run_start`.
- The p150a check sees the driver's chip lock, whoever holds it, and this user's processes with the device files open;
  other users' device handles are not visible without root, and its output says so. Basis: `scripts/device_check.py`
  (docstring, `check_tt`).

## 9. Tolerances

- Every tolerance value is provisional (`PROVISIONAL` in `tests/tolerances.py`). The factor 3 of the rule rests on
  five held-out folds of NumPy computations, none of them a kernel; one `isclose` per (op, output) serves every case
  label of the op, so the label with the largest errors sets it and the others get a loose limit (`op03_bias_grad`
  `db` is the named example). Basis: `tests/tolerances.py` ("Known weaknesses").
- `TT_BF16` is uncalibrated: its NumPy model leaves out the math fidelity, the SFPU's approximations, accumulation in
  16-bit destination registers and the FPU's TF32 operands, so a correct kernel that uses any of them can fail it.
  Basis: `tests/tolerances.py` (`TT_BF16`, "Known weaknesses" 1); `tests/test_tolerances.py` (`TT_BF16_NOTE`).
- The model rounds each output to bfloat16 to nearest with ties to even; the device's pack was observed to round to
  nearest with ties away from zero (`op00_saxpy` `naive`, float32 destination registers, firmware bundle 19.11.0, KMD
  2.9.0). The two differ at exact ties only, and the table's values are unaffected. Basis: `tests/tolerances.py`
  (`TT_BF16`, "Known weaknesses" 3); `tests/test_tt_device.py::test_the_pack_of_saxpy_rounds_ties_away_from_zero`.
- `TT_FP32` fits an output computed in float32 throughout. Coarser arithmetic has no table yet, and its lookup fails
  the test that asks. Basis: `tests/tolerances.py` (`TT_FP32`).

## 10. Float32 and special values on Tenstorrent

- A `Float32` tile reaches the SFPU with its 24 significand bits only when the compute kernel's `ComputeConfig` has
  `fp32_dest_acc_en = true` and the input's circular buffer is `UnpackToDestFp32` in `unpack_to_dest_mode`. With
  `fp32_dest_acc_en` alone each operand is truncated to 10 significand bits (TF32); with the defaults to 7 bits
  (bfloat16), the result cut to bfloat16 as well; a `Float32` add computed either way fails `TT_FP32`. Basis:
  `backends/tt/op.h` ("A Float32 tensor computed in float32");
  `tests/test_tt_device.py::test_float32_tiles_unpacked_to_the_destination_registers_keep_their_bits`,
  `::test_float32_tiles_through_the_source_registers_lose_significand_bits`,
  `::test_a_float32_add_meets_the_fp32_limits_only_with_the_unpack_mode`.
- Measured are a copy (`copy_tile`, `pack_tile`) and the SFPU's `add_binary_tile`, `mul_binary_tile` and
  `mul_unary_tile`, on one core; nothing else. The FPU's operations (`add_tiles`, `matmul_tiles`, ...), which read
  their operands from source registers holding TF32 at most, are not measured. Basis: `backends/tt/op.h` ("A Float32
  tensor computed in float32"); `tests/test_tt_device.py` (module docstring, "The float32 path").
- With the lossless setting the SFPU departs from IEEE binary32 at the ends: subnormal operands are read as zero; a
  subnormal result becomes a zero; a product whose IEEE value is a zero is +0 whatever the signs; a NaN result is
  `0x7fc00000`. Basis: `backends/tt/op.h`;
  `tests/test_tt_device.py::test_the_sfpu_arithmetic_on_float32_registers_departs_from_ieee_at_the_ends`.
- Through the source registers (the two other settings) the truncation model holds for biased exponents 32 to 223 of
  operands and results; below about 16, and for -0, subnormals, infinities and NaN (changed to infinity), the unpacker
  changes values otherwise, which is not modelled. Basis: `tests/test_tt_device.py` (`SOURCE_REGISTER_EXPONENTS`).
- These are observations with firmware bundle 19.11.0 and KMD 2.9.0 at the pinned TT-Metalium commit; the tests fail
  if they change. Basis: `backends/tt/op.h`; `tests/test_tt_device.py` (module docstring).

## 11. The cases are the only inputs

- A kernel is judged on the dumped cases only: the model's shapes at B = 100 and 128, seed 0. A shape the cases do not
  have is not tested: `op00_saxpy`'s n1x and n4x are whole numbers of blocks, and a size with a last partial block is
  tested for `op00_saxpy` alone, on cases the test writes. Basis: `tests/case_files.py` (`DUMP_BATCHES`);
  `ref/case_spec.py`; `tests/test_runner_iterations.py::test_saxpy_writes_the_last_partial_block`.
- The cases hold finite values only, so how a kernel treats NaN and infinities in its inputs is never exercised.
  Basis: `ref/dump_check.py` (rule `finite`).
- BatchNorm's x lies on an exact grid, so that every float32 sum of a channel is exact in any order: a correct kernel
  that does not sum the values as they are (Welford's update) may fail these cases, `op03_bn_bwd` recomputing the
  statistics from x instead of using the given ones cannot be told apart. The grid keeps the sums exact only up to
  B = 148 for the stress cases and about 450 for the benign ones; a larger B raises when the cases are made. The dump
  has B = 100 and 128. Basis: `ref/dump.py` ("Contract notes"); `ref/case_spec.py` (`BN_BENIGN_X`, `BN_STRESS_X`).

## 12. The fake runner

`uv run pytest --backends=fake`, which the CI workflow runs, uses the NumPy fake runner: it registers `stub`,
`passthrough` and `zeros` for every op and no kernel, and has no iteration path. Such a session checks the harness,
not a kernel; the guard, input, determinism and timer checks run only with a hardware runner. Basis:
`tests/fake_runner.py` (module docstring); `.github/workflows/ref.yml`; `tests/test_runner_iterations.py` (module
docstring).

## 13. The test session

- A run that exits 2 with `BK_NOT_IMPLEMENTED op=<op> variant=<v>` as the last line of stderr is an xfail, not a
  failure, for the kinds `stub` and `kernel`: a session can pass while variants are not implemented. Exit 2 without
  that line fails. Basis: `tests/conftest.py` (outcome table);
  `tests/test_runner_case.py::test_exit_2_with_the_sentinel_is_an_xfail`.
- A run longer than `--runner-timeout` (600 s by default) fails: the runner's process group gets SIGTERM, then
  SIGKILL. Nothing else is signalled and no device is reset, so whatever state a hung kernel leaves the card in, the
  harness does not repair it. Basis: `tests/conftest.py` (outcome table, "timeout");
  `tests/test_runner_case.py::test_a_runner_that_hangs_is_ended_with_its_children_and_nothing_else`.

The known limits of `tests/conftest.py` (docstring, "Known limits"):

- Collecting `tests/test_runner_case.py` starts the device check and each present runner's `list`, which its
  parameters need, even when `-k` selects no test that runs on a device (and, by the docstring, under
  `--collect-only`). Basis: `tests/test_runner_case.py::test_the_device_check_runs_once_before_the_runner_starts`
  (the `-k` case).
- A child of a runner that leaves the process group with `setsid` survives a timeout, and can still write into its
  output directory after the harness has emptied it for a later run of the same case. No test pins it.
- A runner that writes outside its output directory is not detected. No test pins it.
- A session in which `--allow-missing-backend` skips every runner test exits 0. Basis: the docstring;
  `tests/test_harness_meta.py::test_outcome_table_row` (row `allow-missing-backend`: the skips are counted in the
  summary, and the session exits 0 when the other tests pass; the case where every runner test is skipped is not run).
- `xfail_strict = true` does not reach the runner tests, whose xfails are `pytest.xfail()` calls, not markers. No test
  pins it.
- With a hardware backend whose runner lists only some ops, a problem in a case of an op no runner lists is not
  reported by `tests/test_runner_case.py` but by the whole-dump assertions of `tests/test_harness_negative.py` and
  `tests/test_tolerances.py`, so running the runner-case file alone can miss it. No test pins it.
- A runner that exits but leaves a child in its process group holding its stdout or stderr is read until
  `--runner-timeout` before it fails: the wait is the whole timeout. Basis:
  `tests/test_runner_case.py::test_a_runner_that_exits_while_a_child_holds_its_output_fails_as_such`.
- The tests that need a directory outside the repository tree are skipped, with the reason shown, when neither
  pytest's base temp nor the system temp lies outside every pytest project (a pytest configuration file in it or above
  it). Basis: `tests/test_runner_case.py::test_a_directory_below_a_pytest_configuration_file_is_not_outside`.
- `tests/runner_options.py` and `tests/conftest.py` each refuse a session without the other, but a session that
  disables both (`-p no:tests.runner_options --noconftest`, or `-c` with another configuration and `--noconftest`)
  loads nothing of the harness and runs the tests with no dump check. Basis: the docstring;
  `tests/test_runner_case.py::test_a_session_cannot_leave_the_dump_check_out` and
  `::test_without_the_options_plugin_the_session_stops_with_the_reason` (the sessions that disable one of the two).
