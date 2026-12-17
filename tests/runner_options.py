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
(`uv run pytest tests --build-dir /elsewhere/build`, without --rootdir) or the configuration
(`-c pyproject.toml`).
"""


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
