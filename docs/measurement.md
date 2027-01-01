# Power state and measurement mode

English | [한국어](measurement.ko.md)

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
family a correctness run may share the card with ([Device commands](device-commands.md)). On a run that times nothing
(`passthrough`,
`passthrough_bf16`, `zeros`, any kind under `--selftest skip-op`) `--measure` is accepted and does nothing: its
`timing.json` has no `measure`. Without it (the default, and every correctness run of the tests) the runners do only the
launches asked for, and since their first samples then come within a second of the start, such runs are mostly not
comparable. `scripts/timer_check.py` runs in measurement mode and shows the state, with the core clocks and the
processes on the card, beside each figure; given two backends it compares them only on the large performance case `n4x`,
measuring the pair in both orders (six runs: A n1x, A n4x, B n4x, B n1x, B n4x, A n4x), and shows both ratios, never
their mean, marking the order line when they are more than 5 % apart. The large performance case is the one name
`LARGE_CASE` in `scripts/timer_check.py` (`n4x`), not a list; comparing on another case changes that name and the runs
the script makes (`schedule`, `prepare_backend`, `prepare_own`).
