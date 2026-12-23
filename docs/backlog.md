# Backlog

Known work that is not done, kept as a list. Nothing here is applied; each entry says what is missing and why it
matters or what it would take. Where an entry is a limit of the harness, `docs/harness-limits.md` describes it.

## Device commands

- **A lock for the device wrapper.** `scripts/with_device.py` holds no lock, so two invocations started together can
  both pass the check (`docs/harness-limits.md`, section 8). A lock file under `out/` would make this user's wrappers
  take turns; it binds other work on the card only if that work takes the same lock.
- **Backends the wrapper is not told of.** The wrapper checks only the backends named, so `uv run pytest` started with
  `cuda` alone opens the other devices unchecked. It could require `cuda,vk,tt` for a `pytest` command without
  `--backends`; it does not read the command today.
- **A check at the end of a session.** The session's and the wrapper's checks are of one moment
  (`docs/harness-limits.md`, section 8). Checking again when the session ends, and saying in the summary when the
  state changed, would show a card taken during the session.
- **A measurement mode for the wrapper.** The wrapper applies the correctness rule (the display family, `rustdesk`
  included); whether the card is idle enough for timing is left to the caller and to `comparable`. A
  `with_device.py --measure` could refuse to start while a process other than graphics-only `Xorg` and `gnome-shell`
  is on the RTX 3090.

## Analysis scripts

- **One copy of `refuse_foreign`.** `scripts/profile_tt.py` has its own copy of `scripts/timer_check.py`'s
  `refuse_foreign`, because the latter does not take the marker's name. A marker argument would remove the copy; both
  scripts' tests would have to run again.
- **Data movement kernels in `tt_disasm.sh`.** `scripts/tt_disasm.sh` disassembles a compute kernel's three TRISC
  ELFs only, not a data movement kernel's BRISC or NCRISC ELF. An option such as `--risc` would cover them.
- **Per-core figures in `profile_tt.py`.** `scripts/profile_tt.py` summarises each program over all its cores and
  shows no core count or per-core figure; `scripts/profile_cuda.sh` and `profile_tt.py` profile one run on one device.
  A kernel on several cores would need the core count beside the per-RISC columns.
- **The cost of reading the device profiler.** `bk_tt` reads the profiler's record after every launch, outside both
  timers; how long that takes is not measured. `scripts/profile_tt.py` could print the wall time around the reads.

## Timing and comparison

- **Card state for `bk_tt`.** `bk_tt` records no card state, so every TT figure of `scripts/timer_check.py` is marked
  not comparable (`docs/harness-limits.md`, section 6). Reading the AI clock and the temperature before and after a
  run, read only, and writing them to `timing.json` would qualify TT times.
- **Comparing other performance cases.** `scripts/timer_check.py` compares two backends on `op00_saxpy` `naive`'s
  `n4x` only (`LARGE_CASE`, one name; `docs/measurement.md`). Comparing a performance case of another op, or several cases,
  needs a comparison mode that takes the op, the variant and the cases as arguments, with a run order for several
  cases.
- **The core-clock order effect.** `bk_vk`'s SM clock depends on what ran on the card before it
  (`backends/vulkan/op.h`), so a two-backend pair can carry the core-clock mark in both orders. Either accept it, or
  give each backend the same idle time before its runs.
- **What `comparable` certifies.** The memory clock and, with `--measure`, the processes on the card; not the core
  clock, not short drops between NVML refreshes, and most runs without `--measure` are not comparable
  (`docs/harness-limits.md`, section 6). Left as it is.

## Tenstorrent arithmetic and formats

- **The float32 path beyond what is measured.** The FPU's operations (`add_tiles`, `matmul_tiles`), the other SFPU
  functions and several cores are not measured (`docs/harness-limits.md`, section 10). When a kernel uses one, the
  same kind of check variant as the float32 path's would measure it.
- **Firmware dependence of the float32 path.** Its observations hold for firmware bundle 19.11.0 and KMD 2.9.0
  (`backends/tt/op.h`); `tests/test_tt_device.py` pins them, so after a firmware or driver change its results show
  whether they still hold.
- **The pack's rounding in the model.** `TT_BF16`'s model rounds outputs ties to even; the device's pack was observed
  to round ties away from zero (`docs/harness-limits.md`, section 9). The values do not change; switching the model to
  ties away from zero would mean deriving `TT_BF16` and its list of uncaught computations again.
- **Special values through the source registers.** What the unpacker does to NaN, -0 and subnormals on the settings
  without `UnpackToDestFp32` is not modelled (`docs/harness-limits.md`, section 10); describing it in
  `backends/tt/op.h`, `Float16_b` tiles included, would let a kernel writer plan for it.
- **A nondeterministic TT tolerance key.** There is none, so a TT variant registered `.deterministic = false` fails
  (`docs/harness-limits.md`, section 7). The key is decided when such a kernel exists.
- **The math fidelity check's dependence.** The runner reads each compute kernel's fidelity through
  `tt::tt_metal::detail::collect_kernel_meta` (`backends/tt/op.h`), a `detail` API; after a change of the pinned
  TT-Metalium commit it has to be checked again.
- **BatchNorm outputs in `Float16_b`.** Nine must-fail BatchNorm computations are not caught in the all-`Float16_b`
  model (`docs/harness-limits.md`, section 3). With every tensor `Float32` they are caught; for any other registration
  the test summary lists what its formats leave uncaught. The formats are chosen with the BatchNorm kernels.

## Harness and tests

- **Tests that need a directory outside the repository.** They are skipped where every temp directory lies inside a
  pytest project (`docs/harness-limits.md`, section 13), as with a `TMPDIR` under `out/`, and run where one lies
  elsewhere, as in CI. Either allow one directory outside the repository, or accept that they run in CI only.
- **Per-kernel access checks on Tenstorrent.** The TT guards miss a write into an output tile's padding, an access
  more than 8 pages away, an offset past the end of a page, a write of the marker's own bits and an input overwritten
  and put back (`docs/harness-limits.md`, sections 1 and 2). Check variants could confirm each human kernel's access
  range once those kernels exist.
- **Which reference a TT kernel is judged against.** That a kernel with `Float16_b` inputs is judged against the
  reference recomputed from its rounded inputs is pinned by a stand-in runner
  (`tests/test_tt_formats.py::test_each_output_is_judged_with_the_table_of_its_format`), not by a device run. Left as
  it is.
- **The known limits of the test session.** `docs/harness-limits.md`, section 13, lists them; each can be taken up
  on request.
- **An unexplained failure of a process test.**
  `tests/test_runner_case.py::test_a_runner_that_exits_while_a_child_holds_its_output_fails_as_such` has failed once,
  with no cause found, and has not failed since; its 5 s deadline for the runner's child to end was deliberately left
  as it is. A failure's message already shows what to look at: `held_output_report` (same file) gives the child's state
  from `/proc`, the runner's process group and its members, and each signal sent to the group with its outcome, which
  `test_run_process_records_each_signal_to_the_group` checks are recorded. The cause is the open item.
- **The order of a runner's writes.** That `timing.json` is written after every output cannot be seen from outside
  `bk_cuda`, `bk_vk` and `bk_tt` (two writes in a row mostly share one modification time) and is not tested
  (`tests/conftest.py`, "Open for the C++ runners"). A record of the writes kept inside the runner would test it.

## Not verified

- **What the harness does not look at.** The TT-Metalium checkout is compared by its commit only
  (`BK_TT_METAL_COMMIT`), not its working tree; the p150a check sees the chip lock and this user's open device files,
  not another user's open handles, which need root (`docs/harness-limits.md`, section 8); the source that decides the
  packer's rounding is not identified (the observed rounding is not the one TT-Metalium's `bfloat16.h` describes:
  `tests/test_tt_device.py`).
- **Unexplained power readings of the RTX 3090.** Power readings well above idle were seen on the RTX 3090 at moments
  when the harness was using only the Tenstorrent card, and they were not explained: no list of the processes on the
  card was taken with them. Whenever a power sample is used as evidence, the card's process list could be recorded
  with it, as measurement mode records `processes_before` and `processes_after` with its timed runs.
