# Build

English | [한국어](build.ko.md)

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
