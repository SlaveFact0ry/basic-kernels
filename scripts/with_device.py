"""Run a command only when the devices it uses are free (CONTEXT §1.7): every device command goes through this script.

Usage: uv run python scripts/with_device.py BACKEND[,BACKEND...] [--wait MINUTES] [--poll SECONDS] -- COMMAND [ARG...]

    BACKEND      cuda, vk (both on the RTX 3090) or tt (the Tenstorrent p150a); several, comma-separated, for a
                 command that uses several devices (a plain `uv run pytest`: cuda,vk,tt)
    --wait       when a device is not available, check again until it is or MINUTES have passed (default 0: no
                 wait, one check)
    --poll       the time between two checks while waiting, in seconds (default 30)
    COMMAND      what to run, after `--`, as given: no shell reads it

The command goes after `--`: it is the only command checked. A pipeline around this script loses its verdict: in
`with_device.py … | head && cmd` the shell reads head's status, so `cmd` runs even when this script exited 75. A
command chained after it is not a checked command: in `with_device.py … && cmd` the shell stops at 75, but after a
check that passed `cmd` starts once COMMAND has ended, with no check of its own. Two limits: a command that opens a
backend not named is not checked for it, and no lock is held, so two invocations started together can both pass (the
check is of that moment).

It runs the check of scripts/device_check.py (check_backends: the same rules as `device_check.py BACKEND...`) for
every named backend and prints its lines to stderr, prefixed "with_device: ". When every backend is available it
replaces itself with COMMAND (exec, so COMMAND's exit status, signals and output are its own); otherwise it does not
start COMMAND and exits EXIT_NOT_AVAILABLE. The decision is this program's: no pipe or `&&` of a shell, whose exit
status could be another program's, is involved.

Exit status: COMMAND's own when it started; 75 not started, a device was not available (busy, or its state could not
be read) at the last check; 64 a usage error (no `--`, an empty command, an unknown backend, a negative time); 127 the
command could not be started (not found, not executable).
"""

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

EXIT_NOT_AVAILABLE = 75  # sysexits.h EX_TEMPFAIL: try again later
EXIT_USAGE = 64  # sysexits.h EX_USAGE
EXIT_NOT_STARTED = 127  # as a shell reports a command it cannot start
DEFAULT_POLL_S = 30.0
PREFIX = "with_device: "


def _device_check():
    """scripts/device_check.py as a module (it sits next to this file; scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("device_check", Path(__file__).with_name("device_check.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


device_check = _device_check()


class UsageError(Exception):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def parse(argv):
    """(backends, wait in seconds, poll in seconds, command) from argv; UsageError when it does not fit the usage."""
    if "--" not in argv:
        raise UsageError("no `--` before the command")
    split = argv.index("--")
    options, command = argv[:split], argv[split + 1:]
    if not command:
        raise UsageError("the command after `--` is empty")
    parser = ArgumentParser(prog="with_device.py", add_help=False)
    parser.add_argument("backends")
    parser.add_argument("--wait", type=float, default=0.0)
    parser.add_argument("--poll", type=float, default=DEFAULT_POLL_S)
    arguments = parser.parse_args(options)
    backends = [name.strip() for name in arguments.backends.split(",")]
    unknown = [name for name in backends if name not in device_check.BACKENDS]
    if unknown or not backends:
        raise UsageError(f"unknown backend {', '.join(map(repr, unknown)) or repr('')} (known: "
                         f"{', '.join(device_check.BACKENDS)})")
    if arguments.wait < 0 or arguments.poll <= 0:
        raise UsageError("--wait must be 0 or more minutes and --poll more than 0 seconds")
    return list(dict.fromkeys(backends)), arguments.wait * 60, arguments.poll, command


def say(lines):
    for line in lines:
        print(PREFIX + line, file=sys.stderr, flush=True)


def wait_until_available(backends, wait_s, poll_s, clock=time.monotonic, sleep=time.sleep):
    """Check the backends, and while one is not available and wait_s has not passed since the first check, check
    again every poll_s (the last wait shortened to end at wait_s). Returns whether every backend was available at the
    last check; prints every check's lines."""
    deadline = clock() + wait_s
    while True:
        report = device_check.check_backends(backends)
        say(report.lines)
        if report.available:
            return True
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        pause = min(poll_s, remaining)
        say([f"not every device is available; checking again in {pause:.0f} s ({remaining:.0f} s of the wait left)"])
        sleep(pause)


def main(argv=None):
    try:
        backends, wait_s, poll_s, command = parse(sys.argv[1:] if argv is None else argv)
    except UsageError as error:
        shown = [part.strip() for part in __doc__.split("\n\n") if part.startswith(("Usage:", "The command goes"))]
        print("\n\n".join(shown) + f"\n\nwith_device.py: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    if not wait_until_available(backends, wait_s, poll_s):
        waited = f" after waiting {wait_s / 60:g} min" if wait_s else ""
        say([f"not started{waited}: not every device of {','.join(backends)} is available: {' '.join(command)}"])
        return EXIT_NOT_AVAILABLE
    sys.stdout.flush()
    try:
        os.execvp(command[0], command)
    except OSError as error:
        say([f"{command[0]} could not be started: {error.strerror}"])
        return EXIT_NOT_STARTED


if __name__ == "__main__":
    sys.exit(main())
