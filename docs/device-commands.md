# Device commands

English | [한국어](device-commands.ko.md)

Every command that uses the RTX 3090 or the Tenstorrent card (a test session with a hardware runner, a runner's `run`
or `info`, `scripts/timer_check.py`, `scripts/profile_cuda.sh`, `scripts/profile_tt.py`) is started through
`scripts/with_device.py`. Commands that open no device are started as they are: `ctest --preset cuda`, `vulkan` and
`tt` (the runners' `list`, `bk_tt describe`, the check programs, the SPIR-V tools, one compile; none of their processes
opens a device file), the [CPU-only checks](../README.md#cpu-only-checks), `scripts/sass_dump.sh`,
`scripts/tt_disasm.sh` and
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
handle or extra hugepage is in use ([The Tenstorrent runner](tt-runner.md)). Two limits: a command that opens a backend
not named is not checked
for it, and the wrapper holds no lock, so two invocations started together can both pass (the check is of that moment).
A test session also checks once, just before its first runner starts, and stops (exit 2) when a device is not available;
`scripts/timer_check.py` checks again before each of its runs, minutes apart, and is itself started through the wrapper
like every device command.
