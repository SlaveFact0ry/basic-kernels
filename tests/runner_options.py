"""The command-line options of the runner tests (tests/conftest.py), and nothing else: a pytest plugin that
pyproject.toml loads with `-p tests.runner_options` in addopts.

Why a plugin and not tests/conftest.py: pytest reads the command line once before it knows the options that
conftest files add, takes every argument that names an existing path for a test path, and looks for the initial
conftest files only along those paths. `--build-dir build/cuda` would then make build/cuda the place to look,
tests/conftest.py would not be loaded, and the session would stop with "unrecognized arguments". A plugin given
with -p is loaded (after pyproject.toml's pythonpath is on sys.path) and its options are known before pytest
reads the command line again to find the initial conftests, so a path given as `--opt PATH` is the option's
value and not a test path.

What a plugin cannot change: before anything is loaded, pytest finds its configuration file (pyproject.toml)
from those same path-like arguments. An existing path inside the repository leads it to the repository's
pyproject.toml. An existing path outside the repository, written as `--opt PATH` with no test path in the
repository on the command line, does not: pytest then reads no configuration, does not load this plugin, and
stops with "unrecognized arguments". The same happens with --rootdir on the command line even when a test path
is given (pytest then does not search the other arguments for its configuration). Write such a path as
`--opt=PATH`, which is one argument and never taken for a test path, or name a test path in the repository
(`uv run python scripts/with_device.py cuda,vk,tt -- uv run pytest tests --build-dir /elsewhere/build`, a device
command like every session with the hardware runners, without --rootdir) or the configuration (`-c pyproject.toml`).

A session without tests/conftest.py is refused (pytest_configure, a usage error, exit 4): the tests need it, as it
runs the session's dump check of the cases before any test reads them and gives these options their meaning
(without it, --cases-dir and the rest would be accepted and ignored). pytest leaves it out under --noconftest,
and when --confcutdir names a directory below tests/ or no test path leads to tests/; `-p no:<its path>` is
refused by pytest itself. Disabling this plugin as well (`-p no:tests.runner_options`, or `-c` with another
configuration) leaves nothing of the harness to refuse anything: tests/conftest.py's Known limits.
"""

from pathlib import Path

import pytest

CONFTEST = Path(__file__).resolve().with_name("conftest.py")
NEEDS_CONFTEST = ("the tests need tests/conftest.py: it runs the session's dump check of the cases (ref.dump --check) "
                  "before any test reads them, and gives the options --backends, --cases-dir and the others their "
                  "meaning")


def pytest_addoption(parser):
    group = parser.getgroup("basic-kernels", "runner tests (tests/conftest.py, tests/runner_options.py)")
    group.addoption("--backends", default="cuda,vk,tt", metavar="LIST",
                    help="runners to test, comma-separated: cuda, vk, tt, fake (default: cuda,vk,tt)")
    group.addoption("--build-dir", default=None, metavar="DIR",
                    help="find every C++ runner as DIR/bin/bk_<backend> (default: $BK_BUILD_DIR; without either, "
                         "build/<preset>/bin/bk_<backend> with preset cuda, vulkan, tt)")
    group.addoption("--cases-dir", default=None, metavar="DIR",
                    help="the cases (default: $BK_CASES_DIR, else cases/); sets BK_CASES_DIR for the session, so "
                         "every test reads the same cases")
    group.addoption("--out-dir", default=None, metavar="DIR",
                    help="the runs' outputs, DIR/<backend>/<op>/<variant>/<case>/ (default: out/)")
    group.addoption("--warmup", type=int, default=10, help="passed to the runners (default: 10)")
    group.addoption("--iters", type=int, default=100, help="passed to the runners, at least 1 (default: 100)")
    group.addoption("--allow-missing-backend", action="store_true",
                    help="skip, and count in the summary, a missing runner or an op without cases (default: fail)")
    group.addoption("--runner-timeout", type=float, default=600.0, metavar="SECONDS",
                    help="end a runner that runs longer, and fail (default: 600)")
    group.addoption("--fake-runner", default=None, metavar="SCRIPT",
                    help="the fake backend's runner, run with this Python (default: tests/fake_runner.py)")


def _conftest_loaded(config):
    return any(getattr(plugin, "__file__", None) and Path(plugin.__file__).resolve() == CONFTEST
               for plugin in config.pluginmanager.get_plugins())


def pytest_configure(config):
    """Refuse a session without tests/conftest.py (module docstring)."""
    if config.getoption("noconftest"):
        raise pytest.UsageError(f"--noconftest: {NEEDS_CONFTEST}; they must not be run with --noconftest")
    if not _conftest_loaded(config):
        raise pytest.UsageError(f"tests/conftest.py is not loaded (a --confcutdir below tests/, or no test path in "
                                f"tests/?): {NEEDS_CONFTEST}; run pytest with test paths in tests/ (the default) "
                                f"and no --confcutdir below it")
