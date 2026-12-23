# Adding an op variant

English | [한국어](adding-a-variant.ko.md)

A variant is one (op, variant) pair: the op one of `common/include/bk/ops.def` (the backends it runs on are listed
there), the variant a name of letters, digits and `_`. Its files' names begin with `<op>_<variant>`
(`op00_saxpy_naive`; the naming rule is `CONTEXT.md` §3's), one set per variant, in the backend's `kernels/`,
`shaders/` and `host/` directories; `op00_saxpy` `naive` is the worked example on every backend. A host file
registers the variant with one macro. The macro rejects an op or variant that is not a name at compile time; the
runner checks every registration when it starts (exit 1, naming each problem: an op not of its backend in `ops.def`,
a variant named `stub`, `passthrough`, `passthrough_bf16` or `zeros`, a pair registered twice, a missing field). For
CUDA and Vulkan `.precision` and `.deterministic` are the tolerance key of the outputs (`tests/tolerances.py`): the
tables are `fp32` with `det` or `nondet`, and a key without a table fails the variant's tests. For TT `.precision` is
what `list` shows (`bf16` when any tensor of the variant is `Float16_b`, else `fp32`; `bk_tt` refuses another value
and the tests fail the variant), and each output is judged with the table of its own format under the registered
determinism, which has a table for `det` only. The build compiles every `.cu` directly in CUDA's `kernels/` and
`host/`, every `.comp` directly in Vulkan's `shaders/` and `.cpp` in its `host/`, and every `.cpp` directly in TT's
`host/`, and does not check their names; another source file there (another extension, or in a subdirectory) stops
the configure step. The directories are searched again at every build, so a new file needs no CMake change.

## CUDA

- `backends/cuda/kernels/op00_saxpy_naive.cu`: the kernel, `__global__ void op00_saxpy_naive(int n, float a, const
  float* x, float* y)`.
- `backends/cuda/host/op00_saxpy_naive.cu`: declares the kernel, launches it on `c.stream()` (grid, block, shared
  memory: `backends/cuda/op.h` says what a launch may contain) and registers it:

  ```cpp
  BK_REGISTER_CUDA(op00_saxpy, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
  ```

  Required: `.launch`, `.precision`, `.deterministic`; `.prepare` (once, before the iterations, untimed: the place
  for `alloc`) is optional. Every `.cu` directly in `kernels/` and `host/` is compiled into `bk_cuda`:
  `cmake --build --preset cuda`, then `build/cuda/bin/bk_cuda list` shows the pair (no device).

## Vulkan

- `backends/vulkan/shaders/op00_saxpy_naive.comp`: the compute shader, compiled by `glslc` to
  `build/vulkan/backends/vulkan/shaders/op00_saxpy_naive.spv`. Its element counts come from push constants: a
  runtime array's `length()` includes the guard after the tensor.
- `backends/vulkan/host/op00_saxpy_naive.cpp`: the run function (pipeline by the shader's stem, descriptor set,
  push constants, dispatches, barriers, submissions: `backends/vulkan/op.h`) and the registration:

  ```cpp
  BK_REGISTER_VK(op00_saxpy, naive, run, {.precision = "fp32", .deterministic = true});
  ```

  Required: the run function, `.precision`, `.deterministic`. Every `.comp` directly in `shaders/` and every `.cpp`
  directly in `host/` is built: `cmake --build --preset vulkan`, then `build/vulkan/bin/bk_vk list`.

## Tenstorrent

- `backends/tt/kernels/compute/op00_saxpy_naive.cpp`: the compute kernel;
  `backends/tt/kernels/dataflow/op00_saxpy_naive_read.cpp` and `op00_saxpy_naive_write.cpp`: the data movement
  kernels. CMake does not compile these: the TT runtime compiles them when a run builds its programs (the first run
  that uses one), from the paths the host file gives (`c.kernel_path("compute/op00_saxpy_naive.cpp")`).
- `backends/tt/host/op00_saxpy_naive.cpp`: the build function (circular buffers, cores, kernels, runtime arguments,
  programs: `backends/tt/op.h`) and the registration:

  ```cpp
  BK_REGISTER_TT(op00_saxpy, naive, build,
                 {.precision = "bf16",
                  .deterministic = true,
                  .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                  .format = tt::DataFormat::Float16_b});
  ```

  Required: the build function, `.precision`, `.deterministic`, `.math_fidelity`, `.format`; optional `.formats`,
  `.view`, `.padding` (the table in [The Tenstorrent runner](tt-runner.md); `backends/tt/op.h` has every check). There
  is no tolerance key
  for a nondeterministic TT variant yet: one registered `.deterministic = false` fails its tests. Every `.cpp`
  directly in `host/` is built into the runner library: `cmake --build --preset tt`, then `build/tt/bin/bk_tt list`
  and `build/tt/bin/bk_tt describe op00_saxpy --variant naive` (no device).

## Testing, measuring, machine code

The runner tests run every listed variant on every case of its op; `-k` selects one by its id,
`<backend>/<op>/<variant>/<case>`. They use the device, so they go through the wrapper:

```bash
uv run python scripts/with_device.py cuda -- uv run pytest --backends=cuda tests/test_runner_case.py -k "cuda/op00_saxpy/naive/"
uv run python scripts/with_device.py tt -- uv run pytest --backends=tt tests/test_runner_case.py -k "tt/op00_saxpy/naive/"
```

A TT variant with a `Float16_b` input runs on the derived case the tests make under `out/bf16_cases/` (its inputs
rounded to bfloat16 once, the reference recomputed from them: `ref/bf16_case.py`). For a direct run outside the tests,
`uv run python -m ref.bf16_case cases/<op>/<case> --out <dir> --describe <file>` makes that case from the output of
`bk_tt describe <op> --variant <v>` saved in `<file>`, and prints the case directory to run. The summary of a session
shows, per output judged, the largest error against its limit ("kernel outputs") and, for a TT kernel, the must-fail
computations its formats' limits do not catch (`docs/harness-limits.md`). A whole session on every backend:
`uv run python scripts/with_device.py cuda,vk,tt -- uv run pytest`.

Times: a run with `--measure` (`bk_cuda`, `bk_vk`; `bk_tt` has no measurement mode), its `timing.json` gathered by
`scripts/timing_table.py`:

```bash
uv run python scripts/with_device.py cuda -- build/cuda/bin/bk_cuda run op00_saxpy --variant naive --case cases/op00_saxpy/n4x --out out/runs/cuda --measure
uv run python scripts/timing_table.py out/runs
```

`scripts/timer_check.py` times `op00_saxpy naive` only (the timer check and the two-backend comparison), not another
variant. Profiles: `scripts/profile_cuda.sh OP VARIANT CASE_DIR` and `scripts/profile_tt.py OP VARIANT CASE_DIR`
([Analysis scripts](analysis-scripts.md)); there is no profiling script for Vulkan. Machine code:
`scripts/sass_dump.sh NAME` (the CUDA kernels whose
name contains `NAME`), `scripts/tt_disasm.sh KERNEL` (a compute kernel by its file's stem, after a run has compiled
it); for Vulkan, `spirv-dis build/vulkan/backends/vulkan/shaders/<shader>.spv` shows the SPIR-V the build made (the
`ctest --preset vulkan` checks use the SDK's `spirv-dis`), and no script here shows the machine code the driver
compiles from it.
