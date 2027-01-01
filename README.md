# basic-kernels

English | [한국어](README.ko.md)

basic-kernels is a project to implement the layers of
[*Deep Learning from Scratch*, vol. 1](https://github.com/WegraLee/deep-learning-from-scratch) as hand-written
kernels on three backends — CUDA, Vulkan compute, and Tenstorrent TT-Metalium — and to compare the predicted cost,
the measured time, and the machine code of each op across the backends.

A harness around the kernels checks every kernel against a NumPy reference derived from the book's code (`op00_saxpy`,
the harness's example op, is not from the book), run in float64 and in float32. It generates deterministic test cases,
runs each backend through one runner CLI, compares the outputs under per-backend tolerances, and times the op body with
device-side timers.

Today the tree has `naive` kernels for `op00_saxpy` on all three backends and, on CUDA, for every `op01` to `op05` op:
ReLU forward and backward, Adam, softmax with cross-entropy loss, BatchNorm forward and backward, the bias gradient,
the two GEMM gradients, im2col and col2im ([Status](#status)).

## Highlights

- **A NumPy reference for every op.** The test cases are deterministic; each output is compared with the float32 or
  float64 expected output that its tolerance entry selects. [Adding an op variant](docs/adding-a-variant.md)
- **One runner per backend, timed on the device.** `bk_cuda`, `bk_vk` and `bk_tt` time the op with `cudaEvent`,
  `vk_timestamp` and `tt_device_profiler`.
  [What the device time encloses](docs/harness-limits.md#6-what-the-device-time-and-the-host-wall-time-enclose),
  [the Tenstorrent runner](docs/tt-runner.md)
- **CUDA and Vulkan times say whether they can be compared.** `bk_cuda` and `bk_vk` record the card's state
  (`power_state`) and a `comparable` flag with each timed run. `scripts/timer_check.py` measures a pair of backends in
  both orders and shows both ratios, never their mean. [Power state and measurement mode](docs/measurement.md)
- **Guard regions around device tensors.** The runner checks them after every launch, and a changed guard ends the run
  with exit 1. [What the guards catch and what they do not](docs/harness-limits.md#1-out-of-range-access)
- **Machine code of the kernels.** Scripts print the SASS of the CUDA kernels and the code of a TT compute kernel on its
  three TRISC processors ([Analysis scripts](docs/analysis-scripts.md)). For Vulkan, `spirv-dis` shows the SPIR-V; no
  script shows the machine code the driver compiles from it.

## Status

| Op | What it is | CUDA | Vulkan | TT-Metalium |
| --- | --- | --- | --- | --- |
| `op00_saxpy` | `y = a * x + y` | `naive` | `naive` | `naive` |
| `op01_relu_fwd` | ReLU, forward | `naive` | — | — |
| `op01_relu_bwd` | ReLU, backward | `naive` | — | — |
| `op01_adam` | Adam update | `naive` | — | — |
| `op02_softmax_ce` | softmax with cross-entropy loss, forward and backward | `naive` | — | — |
| `op03_bn_fwd` | BatchNorm, forward | `naive` | — | — |
| `op03_bn_bwd` | BatchNorm, backward | `naive` | — | — |
| `op03_bias_grad` | bias gradient of convolution and affine | `naive` | — | — |
| `op04_gemm_tn` | `c = a.T @ b`: weight gradient of convolution and affine | `naive` | — | — |
| `op04_gemm_nt` | `c = a @ b.T`: input gradient of affine | `naive` | — | — |
| `op05_im2col` | im2col of the convolution's forward pass | `naive` | — | — |
| `op05_col2im` | col2im of the convolution's and pooling's backward passes | `naive` | — | not a TT op |
| `int_gemm_nn` | `c = a @ b`: forward product of convolution and affine | — | — | — |
| `int_maxpool_fwd` | max pooling, forward | — | — | — |
| `int_maxpool_bwd` | max pooling, backward | — | — | — |
| `int_bias_add` | bias add of convolution and affine | — | — | — |

A cell names the kernel variants in the tree; it does not say that they have been measured. `—` is an op with no
kernel in the tree yet, and `op00_saxpy` is the harness's own end-to-end example. The hardware is an RTX 3090 (CUDA,
Vulkan) and a Tenstorrent p150a (TT-Metalium).

## Example output

| Backend | Run | Timer | Warm-up / iters | `median_ms` | `measure` | `comparable` | `core_clock_mhz` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cuda` | `n4x` | `cudaEvent` | 10 / 100 | 0.06349 | `true` | `true` | `1695-1695` |
| `cuda` | `n4x_after_vk` | `cudaEvent` | 10 / 100 | 0.06349 | `true` | `true` | `1695-1695` |
| `vk` | `n4x` | `vk_timestamp` | 10 / 100 | 0.06389 | `true` | `true` | `1215-1335` |
| `vk` | `n4x_after_cuda` | `vk_timestamp` | 10 / 100 | 0.06282 | `true` | `true` | `1770-1965` |
| `tt` | `n4x` | `tt_device_profiler` | 10 / 100 | 2.045 | `-` | `-` | `-` |

Op `op00_saxpy`, variant `naive`, case `n4x` (4 × 2^20 elements), recorded by `scripts/timer_check.py` on 2026-12-20
(CUDA, Vulkan) and 2026-12-19 (TT) and listed by `scripts/timing_table.py`. `median_ms` is rounded here to 4 significant
digits; the other values are as printed. `comparable` certifies the memory clock, not the core clock. The TT run takes
the case with its inputs rounded to bfloat16. `bk_tt` has no measurement mode, so its time is recorded without `measure`
and `comparable` and is not a figure to compare. These rows are not a comparison of backends; `scripts/timer_check.py`
compares them.

## Who wrote what

The harness is agent-built and human-verified; the kernels are hand-written.

Per-op kernels and launch settings (the per-op files in `kernels/`, `shaders/` and `host/`), the microbenchmarks in
`bench/`, and the logs in `notes/` are written by hand. Everything else is the verification and timing harness,
including `op00_saxpy`, its end-to-end example op on every backend.

## Build

The build needs CMake 3.24 or newer and Ninja. The presets are `ref-only` (no GPU toolchain), `cuda`, `vulkan`, `tt` and
`all`; the runners are written to `build/<preset>/bin/`.

```bash
cmake --preset <preset>
cmake --build --preset <preset>
```

Compilers, SDK paths and the start-up checks are in [docs/build.md](docs/build.md).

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

## Documentation

| Page | What it covers |
| --- | --- |
| [Build](docs/build.md) | presets, compilers, paths, the checks after a build, options of `bk_vk` |
| [The Tenstorrent runner](docs/tt-runner.md) | the launcher and its environment, what a run does, registration fields |
| [Power state and measurement mode](docs/measurement.md) | `power_state`, `comparable`, `--measure`, comparing two backends |
| [Device commands](docs/device-commands.md) | the wrapper that checks a device before a command uses it |
| [Analysis scripts](docs/analysis-scripts.md) | machine code, profiles, the table of recorded times |
| [Adding an op variant](docs/adding-a-variant.md) | files and registration per backend, testing, measuring |
| [What the harness does not catch](docs/harness-limits.md) | the limits of each check, with the test or file each rests on |
| [Backlog](docs/backlog.md) | known work that is not done |

## Layout

```text
basic-kernels/
├── CONTEXT.md                # project context: descriptions kept current, rules changed only with the owner's consent
├── README.md
├── README.ko.md              # Korean translation of README.md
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
│   ├── cuda/   {kernels/, host/, runner.cu}              # -> bk_cuda
│   ├── vulkan/ {vk/, shaders/, host/, checks/, runner.cpp, busy.cpp}  # -> bk_vk
│   └── tt/     {kernels/, host/, checks/, launcher.cpp, runner.cpp, iterations.cpp, buffer.cpp, ...}  # -> bk_tt
├── bench/                    # microbenchmarks: cuda/, vulkan/, tt/
├── docs/                     # the six pages on the next line each have a Korean .ko.md
│   ├── build.md  tt-runner.md  measurement.md  device-commands.md  analysis-scripts.md  adding-a-variant.md
│   ├── harness-limits.md     # what the harness does not catch
│   └── backlog.md            # work not done
├── tests/                    # conftest.py, tolerances.py, compare.py, test_*.py
├── notes/                    # per-op logs
└── scripts/
```

op04 CUDA starts from v4g2b in the author's cuda-kernels repository, commit 1a6ffdccacc89d811663a9493e8a0ecc7a21f099. Not vendored.

The TT kernels and their host files under `backends/tt/` follow the TT-Metalium programming examples of
[tt-metal](https://github.com/tenstorrent/tt-metal) (`tt_metal/programming_examples/`, chiefly `eltwise_binary` and
`eltwise_sfpu`), commit 8b98410e730bb504fea43a88609756e34821d91d: © 2025 Tenstorrent USA, Inc., licensed under
Apache-2.0. The `op00_saxpy` files name the example each was derived from in its header.
