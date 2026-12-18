# basic-kernels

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

A timed run of `bk_cuda` or `bk_vk` records the card's state in `timing.json` (`power_state`, read through NVML,
which the driver provides; `common/include/bk/power_state.h`): the pstate and the memory and SM clocks of the sample
before the first timed launch and of the one after the last, the lowest and highest clocks over all of them, and
whether each was taken late enough to show the state since the run began (a second after the runner began reading).
`comparable` is true when every sample at the timed launches was and had at least 0.97 of the card's maximum memory
clock, the state a CUDA process sits in. It certifies the memory clock, not the core clock: a kernel bound by
arithmetic can still take different times on two comparable backends. Nor does it rule out a short drop: NVML's
readings refresh only about every half second, so a drop to a lower state that lasts less than one refresh, between
samples or within one, is not seen, and such a run can still be recorded comparable. It qualifies the times; no test
verdict depends on it.

`bk_cuda run ... --measure` and `bk_vk run ... --measure` turn on measurement mode, which `timing.json` records as
`measure` with what the mode did in `power_state`: before the first timed launch a lead-in of up to 6 s until a fresh
sample shows that state (`bk_cuda`: a time-based warm-up, more launches of the op itself; `bk_vk`: copies of its own
on a second queue, which it also keeps up between its launches), all outside the timed interval, so a measured run
takes a few seconds longer. Without it (the default, and every correctness run of the tests) the runners do only the
launches asked for, and since their first samples then come within a second of the start, such runs are mostly not
comparable. `scripts/timer_check.py` runs in measurement mode and shows the state, with the core clocks, beside each
figure; given two backends it compares their runs of the same case.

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
├── CONTEXT.md                # project context and rules (read-only)
├── README.md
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
│   ├── cuda/   {kernels/, host/, gemm/, runner.cu}       # -> bk_cuda
│   ├── vulkan/ {vk/, shaders/, host/, checks/, runner.cpp, busy.cpp}  # -> bk_vk
│   └── tt/     {kernels/dataflow/, kernels/compute/, host/, runner.cpp}  # -> bk_tt
├── bench/                    # microbenchmarks: cuda/, vulkan/, tt/
├── tests/                    # conftest.py, tolerances.py, compare.py, test_*.py
├── notes/                    # per-op logs
└── scripts/
```

Division of roles: the harness is agent-built and human-verified; the kernels are hand-written.

Per-op kernels and launch settings (the per-op files in `kernels/`, `shaders/` and `host/`), the microbenchmarks in
`bench/`, and the logs in `notes/` are written by hand. Everything else is the verification and timing harness;
`op00_saxpy` is its end-to-end example op on every backend.
