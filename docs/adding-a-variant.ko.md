# op 변형 추가하기

[English](adding-a-variant.md) | 한국어

변형은 (op, variant) 쌍 하나입니다. op는 `common/include/bk/ops.def`에 있는 것 중 하나이고(실행되는 백엔드도 거기에 적혀
있습니다), variant는 영문자, 숫자, `_`로 된 이름입니다. 변형의 파일 이름은 `<op>_<variant>`로
시작하며(`op00_saxpy_naive`. 이름 규칙은 `CONTEXT.md` §3의 것입니다), 변형마다 한 벌을 백엔드의 `kernels/`, `shaders/`,
`host/` 디렉터리에 둡니다. `op00_saxpy` `naive`는 모든 백엔드에 있는 작업 예제입니다. 호스트 파일은 매크로 하나로 변형을
등록합니다. 이 매크로는 op나 variant가 이름이 아니면 컴파일 시점에 거부합니다. 러너는 시작할 때 모든 등록을 점검하며,
문제가 있으면 각 문제를 명시하고 종료 코드 1로 끝납니다. 문제가 되는 것은 `ops.def`에서 해당 백엔드에 속하지 않는 op,
이름이 `stub`, `passthrough`, `passthrough_bf16`, `zeros` 중 하나인 변형, 두 번 등록된 쌍, 누락된 필드입니다. CUDA와
Vulkan에서 `.precision`과 `.deterministic`은 출력의 허용 오차 키입니다(`tests/tolerances.py`). 표는 `fp32`와 `det` 또는
`nondet`의 조합이며, 표가 없는 키는 그 변형의 테스트를 실패하게 합니다. TT에서 `.precision`은 `list`가 보여 주는
값입니다(변형의 텐서 중 하나라도 `Float16_b`이면 `bf16`, 아니면 `fp32`이며, `bk_tt`는 다른 값을 거부하고 테스트는 그
변형을 실패로 처리합니다). 각 출력은 등록된 결정성 아래에서 자기 포맷의 표로 판정하며, 이 표는 `det`에 대해서만
있습니다. 빌드는 CUDA의 `kernels/`와 `host/` 바로 아래의 모든 `.cu`, Vulkan의 `shaders/` 바로 아래의 모든 `.comp`와
`host/` 바로 아래의 모든 `.cpp`, TT의 `host/` 바로 아래의 모든 `.cpp`를 컴파일하며, 그 이름은 점검하지 않습니다. 그곳에
다른 소스 파일(다른 확장자이거나 하위 디렉터리에 있는 파일)이 있으면 configure 단계가 중단됩니다. 디렉터리는 빌드할
때마다 다시 검색하므로, 새 파일을 추가해도 CMake를 변경할 필요가 없습니다.

## CUDA

- `backends/cuda/kernels/op00_saxpy_naive.cu`: 커널, `__global__ void op00_saxpy_naive(int n, float a, const
  float* x, float* y)`입니다.
- `backends/cuda/host/op00_saxpy_naive.cu`: 커널을 선언하고, `c.stream()`에서 launch하고(그리드, 블록, 공유 메모리.
  launch 하나에 무엇이 들어갈 수 있는지는 `backends/cuda/op.h`에 있습니다), 등록합니다.

  ```cpp
  BK_REGISTER_CUDA(op00_saxpy, naive, {.launch = launch}, {.precision = "fp32", .deterministic = true});
  ```

  필수: `.launch`, `.precision`, `.deterministic`. `.prepare`(반복 전에 한 번, 시간을 재지 않고 실행되며, `alloc`을 하는
  곳입니다)는 선택입니다. `kernels/`와 `host/` 바로 아래의 모든 `.cu`는 `bk_cuda`로 컴파일됩니다.
  `cmake --build --preset cuda`를 실행한 뒤 `build/cuda/bin/bk_cuda list`가 이 쌍을 보여 줍니다(기기 없음).

## Vulkan

- `backends/vulkan/shaders/op00_saxpy_naive.comp`: compute 셰이더이며, `glslc`가
  `build/vulkan/backends/vulkan/shaders/op00_saxpy_naive.spv`로 컴파일합니다. 원소 수는 push constant로 받습니다. 런타임
  배열의 `length()`에는 텐서 뒤의 가드가 포함되기 때문입니다.
- `backends/vulkan/host/op00_saxpy_naive.cpp`: 실행 함수(셰이더의 확장자를 뺀 파일 이름으로 찾는 파이프라인, descriptor
  set, push constant, 디스패치, 배리어, 제출: `backends/vulkan/op.h`)와 등록입니다.

  ```cpp
  BK_REGISTER_VK(op00_saxpy, naive, run, {.precision = "fp32", .deterministic = true});
  ```

  필수: 실행 함수, `.precision`, `.deterministic`. `shaders/` 바로 아래의 모든 `.comp`와 `host/` 바로 아래의 모든 `.cpp`가
  빌드됩니다. `cmake --build --preset vulkan`을 실행한 뒤 `build/vulkan/bin/bk_vk list`를 실행합니다.

## Tenstorrent

- `backends/tt/kernels/compute/op00_saxpy_naive.cpp`: compute 커널입니다.
  `backends/tt/kernels/dataflow/op00_saxpy_naive_read.cpp`와 `op00_saxpy_naive_write.cpp`: 데이터 이동(data movement)
  커널입니다. CMake는 이 파일들을 컴파일하지 않습니다. 실행이 프로그램을 빌드할 때(그 커널을 사용하는 첫 실행에서) TT 런타임이
  호스트 파일이 주는 경로(`c.kernel_path("compute/op00_saxpy_naive.cpp")`)에서 컴파일합니다.
- `backends/tt/host/op00_saxpy_naive.cpp`: 빌드 함수(circular buffer, 코어, 커널, 런타임 인자, 프로그램:
  `backends/tt/op.h`)와 등록입니다.

  ```cpp
  BK_REGISTER_TT(op00_saxpy, naive, build,
                 {.precision = "bf16",
                  .deterministic = true,
                  .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                  .format = tt::DataFormat::Float16_b});
  ```

  필수: 빌드 함수, `.precision`, `.deterministic`, `.math_fidelity`, `.format`. 선택: `.formats`, `.view`,
  `.padding`([Tenstorrent 러너](tt-runner.ko.md)의
  표. 모든 점검은 `backends/tt/op.h`에 있습니다). 비결정적 TT 변형을 위한 허용 오차 키는 아직 없으므로,
  `.deterministic = false`로 등록한 변형은 테스트에 실패합니다. `host/` 바로 아래의 모든 `.cpp`는 러너 라이브러리로 빌드됩니다.
  `cmake --build --preset tt`를 실행한 뒤 `build/tt/bin/bk_tt list`와
  `build/tt/bin/bk_tt describe op00_saxpy --variant naive`를 실행합니다(기기 없음).

## 테스트, 측정, 기계어 코드

러너 테스트는 목록에 있는 모든 변형을 그 op의 모든 케이스에서 실행합니다. `-k`는 id `<backend>/<op>/<variant>/<case>`로 하나를
선택합니다. 러너 테스트는 기기를 사용하므로 래퍼를 통해 실행합니다.

```bash
uv run python scripts/with_device.py cuda -- uv run pytest --backends=cuda tests/test_runner_case.py -k "cuda/op00_saxpy/naive/"
uv run python scripts/with_device.py tt -- uv run pytest --backends=tt tests/test_runner_case.py -k "tt/op00_saxpy/naive/"
```

`Float16_b` 입력이 있는 TT 변형은 테스트가 `out/bf16_cases/` 아래에 만드는 파생 케이스로 실행됩니다(입력을 bfloat16으로 한 번
반올림하고, 그 입력으로 기준값을 다시 계산한 것입니다. `ref/bf16_case.py`). 테스트 밖에서 직접 실행할 때는
`uv run python -m ref.bf16_case cases/<op>/<case> --out <dir> --describe <file>`이 `<file>`에 저장해 둔
`bk_tt describe <op> --variant <v>`의 출력으로 그 케이스를 만들고, 실행할 케이스 디렉터리를 출력합니다. 세션의 요약은 판정한
출력마다 가장 큰 오차를 그 한계와 견주어 보여 주고("kernel outputs"), TT 커널에 대해서는 반드시 실패해야 하는(must-fail) 계산 중
그 포맷들의 한계가 잡아내지 못하는 것도 보여 줍니다(`docs/harness-limits.md`). 모든 백엔드에 대한 전체 세션은
`uv run python scripts/with_device.py cuda,vk,tt -- uv run pytest`입니다.

시간: `--measure`를 준 실행(`bk_cuda`, `bk_vk`. `bk_tt`에는 측정 모드가 없습니다)을 하고, 그 `timing.json`을
`scripts/timing_table.py`로 모읍니다.

```bash
uv run python scripts/with_device.py cuda -- build/cuda/bin/bk_cuda run op00_saxpy --variant naive --case cases/op00_saxpy/n4x --out out/runs/cuda --measure
uv run python scripts/timing_table.py out/runs
```

`scripts/timer_check.py`는 `op00_saxpy naive`의 시간만 재며(타이머 점검과 두 백엔드 비교), 다른 변형의 시간은 재지 않습니다.
프로파일: `scripts/profile_cuda.sh OP VARIANT CASE_DIR`과 `scripts/profile_tt.py OP VARIANT CASE_DIR`을
씁니다([분석 스크립트](analysis-scripts.ko.md)). Vulkan용
프로파일링 스크립트는 없습니다. 기계어 코드: `scripts/sass_dump.sh NAME`(이름에 `NAME`이 들어 있는 CUDA 커널)과
`scripts/tt_disasm.sh KERNEL`(확장자를 뺀 파일 이름으로 지정한 compute 커널. 어떤 실행이 그 커널을 컴파일한 뒤에 씁니다)을
씁니다. Vulkan에서는 `spirv-dis build/vulkan/backends/vulkan/shaders/<shader>.spv`가 빌드가 만든 SPIR-V를 보여
줍니다(`ctest --preset vulkan`의 점검은 SDK의 `spirv-dis`를 사용합니다). 드라이버가 SPIR-V에서 컴파일하는 기계어 코드를 보여 주는
스크립트는 여기에 없습니다.
