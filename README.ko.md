# basic-kernels

[English](README.md) | 한국어

basic-kernels는 [*Deep Learning from Scratch*, vol. 1](https://github.com/WegraLee/deep-learning-from-scratch)
(《밑바닥부터 시작하는 딥러닝》 1권)의 계층들을 세 백엔드(CUDA, Vulkan compute, Tenstorrent TT-Metalium)에서 손으로 작성한
커널로 구현하고, 각 op의 예측 비용, 측정 시간, 기계어 코드를 백엔드 사이에서 비교하는 프로젝트입니다.

커널을 둘러싼 하네스는 책의 코드에서 도출한 NumPy 기준 구현(하네스의 예제 op인 `op00_saxpy`는 책에 나온 것이 아닙니다)을
float64와 float32로 실행하고, 모든 커널을 그 결과와 대조해 점검합니다. 하네스는 결정적 테스트 케이스를 생성하고, 각 백엔드를
하나의 러너 CLI로 실행하고, 백엔드별 허용 오차로 출력을 비교하고, 기기 쪽 타이머로 op 본체의 시간을 잽니다.

현재 저장소에는 세 백엔드 모두에 `op00_saxpy`의 `naive` 커널이 있고, CUDA에는 `op01`부터 `op05`까지 모든 op의 `naive`
커널이 있습니다. ReLU forward와 backward, Adam, softmax와 cross-entropy 손실, BatchNorm forward와 backward, 편향 기울기,
GEMM 기울기 두 가지, im2col, col2im입니다([현황](#현황)).

## 주요 특징

- **모든 op에 NumPy 기준 구현이 있습니다.** 테스트 케이스는 결정적이며, 각 출력은 허용 오차 항목이 지정한 float32 또는
  float64 기대 출력과 비교합니다. [op 변형 추가하기](docs/adding-a-variant.ko.md)
- **백엔드마다 러너가 하나 있고, 시간은 기기에서 잽니다.** `bk_cuda`, `bk_vk`, `bk_tt`는 각각 `cudaEvent`, `vk_timestamp`,
  `tt_device_profiler`로 op의 시간을 잽니다.
  [기기 시간에 포함되는 것(영어)](docs/harness-limits.md#6-what-the-device-time-and-the-host-wall-time-enclose),
  [Tenstorrent 러너](docs/tt-runner.ko.md)
- **CUDA와 Vulkan의 시간 측정에는 비교 가능 여부가 함께 기록됩니다.** `bk_cuda`와 `bk_vk`는 시간을 재는 실행마다 카드의
  상태(`power_state`)와 `comparable` 값을 기록합니다. `scripts/timer_check.py`는 백엔드 쌍을 두 순서로 모두 측정하고 두
  비율을 모두 보여 주며, 평균은 결코 보여 주지 않습니다. [전력 상태와 측정 모드](docs/measurement.ko.md)
- **기기 텐서 앞뒤에 가드 영역을 둡니다.** 러너는 launch마다 그 뒤에 가드를 점검하며, 가드가 바뀌었으면 실행은 종료 코드 1로
  끝납니다. [가드가 잡는 것과 잡지 못하는 것(영어)](docs/harness-limits.md#1-out-of-range-access)
- **커널의 기계어 코드.** 스크립트가 CUDA 커널의 SASS와, 세 TRISC 프로세서에서 실행되는 TT compute 커널의 코드를
  출력합니다([분석 스크립트](docs/analysis-scripts.ko.md)). Vulkan에서는 `spirv-dis`가 SPIR-V를 보여 주며, 드라이버가 SPIR-V에서
  컴파일하는 기계어 코드를 보여 주는 스크립트는 없습니다.

## 현황

| Op | 내용 | CUDA | Vulkan | TT-Metalium |
| --- | --- | --- | --- | --- |
| `op00_saxpy` | `y = a * x + y` | `naive` | `naive` | `naive` |
| `op01_relu_fwd` | ReLU, forward | `naive` | — | — |
| `op01_relu_bwd` | ReLU, backward | `naive` | — | — |
| `op01_adam` | Adam 갱신 | `naive` | — | — |
| `op02_softmax_ce` | softmax와 cross-entropy 손실, forward와 backward | `naive` | — | — |
| `op03_bn_fwd` | BatchNorm, forward | `naive` | — | — |
| `op03_bn_bwd` | BatchNorm, backward | `naive` | — | — |
| `op03_bias_grad` | convolution과 affine의 편향 기울기 | `naive` | — | — |
| `op04_gemm_tn` | `c = a.T @ b`: convolution과 affine의 가중치 기울기 | `naive` | — | — |
| `op04_gemm_nt` | `c = a @ b.T`: affine의 입력 기울기 | `naive` | — | — |
| `op05_im2col` | convolution forward의 im2col | `naive` | — | — |
| `op05_col2im` | convolution backward와 pooling backward의 col2im | `naive` | — | TT 대상 아님 |
| `int_gemm_nn` | `c = a @ b`: convolution과 affine의 forward 행렬 곱 | — | — | — |
| `int_maxpool_fwd` | max pooling, forward | — | — | — |
| `int_maxpool_bwd` | max pooling, backward | — | — | — |
| `int_bias_add` | convolution과 affine의 편향 덧셈 | — | — | — |

각 칸은 저장소에 있는 커널 변형의 이름이며, 측정했다는 뜻은 아닙니다. `—`는 아직 저장소에 커널이 없는 op이며,
`op00_saxpy`는 하네스 자체의 엔드투엔드 예제입니다. 하드웨어는 RTX 3090(CUDA, Vulkan)과 Tenstorrent p150a(TT-Metalium)입니다.

## 출력 예시

| 백엔드 | 실행 | 타이머 | 워밍업 / 반복 | `median_ms` | `measure` | `comparable` | `core_clock_mhz` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cuda` | `n4x` | `cudaEvent` | 10 / 100 | 0.06349 | `true` | `true` | `1695-1695` |
| `cuda` | `n4x_after_vk` | `cudaEvent` | 10 / 100 | 0.06349 | `true` | `true` | `1695-1695` |
| `vk` | `n4x` | `vk_timestamp` | 10 / 100 | 0.06389 | `true` | `true` | `1215-1335` |
| `vk` | `n4x_after_cuda` | `vk_timestamp` | 10 / 100 | 0.06282 | `true` | `true` | `1770-1965` |
| `tt` | `n4x` | `tt_device_profiler` | 10 / 100 | 2.045 | `-` | `-` | `-` |

op `op00_saxpy`, 변형 `naive`, 케이스 `n4x`(원소 4 × 2^20개)이며, `scripts/timer_check.py`가 2026-12-20(CUDA, Vulkan)과
2026-12-19(TT)에 기록하고 `scripts/timing_table.py`가 표로 모은 값입니다. `median_ms`는 여기에서 유효숫자 4자리로
반올림했으며, 다른 값은 출력된 그대로입니다. `comparable`이 보증하는 것은 메모리 클럭이지 코어 클럭이 아닙니다. TT 실행은
입력을 bfloat16으로 반올림한 케이스를 사용합니다. `bk_tt`에는 측정 모드가 없으므로 그 시간은 `measure`와 `comparable` 없이
기록되며, 비교할 수치가 아닙니다. 이 행들은 백엔드 비교가 아닙니다. 비교는 `scripts/timer_check.py`가 합니다.

## 역할 분담

하네스는 에이전트가 만들고 사람이 검증했으며, 커널은 손으로 작성합니다.

op별 커널과 launch 설정(`kernels/`, `shaders/`, `host/`의 op별 파일), `bench/`의 마이크로벤치마크, `notes/`의 기록은
손으로 작성합니다. 그 밖의 모든 것은 검증 및 시간 측정 하네스이며, 모든 백엔드에 있는 하네스의 엔드투엔드 예제 op인
`op00_saxpy`도 여기에 포함됩니다.

## 빌드

빌드에는 CMake 3.24 이상과 Ninja가 필요합니다. 프리셋은 `ref-only`(GPU 툴체인 불필요), `cuda`, `vulkan`, `tt`, `all`이며,
러너는 `build/<preset>/bin/`에 생성됩니다.

```bash
cmake --preset <preset>
cmake --build --preset <preset>
```

컴파일러, SDK 경로, 시작 점검은 [docs/build.ko.md](docs/build.ko.md)에 있습니다.

## CPU 전용 점검

```bash
uv sync --locked
uv run python -m ref.dump --batch 100 --batch 128   # cases/에 생성합니다
uv run pytest --backends=fake
```

기본적으로 `pytest`는 러너 `cuda,vk,tt`를 테스트하며, 러너가 없으면 실패입니다. `--backends=fake`는 그 대신 NumPy 가짜
러너(`tests/fake_runner.py`)를 사용합니다. GPU나 Tenstorrent 카드가 없으면 `uv run pytest --backends=fake`를 실행하십시오. 러너가
없을 때의 실패 메시지가 이 명령을 알려 줍니다.

푸시하기 전에 변경 사항을 스테이징하고 `scripts/check_public.sh`를 실행하십시오(머신 경로, 사용자 이름과 호스트 이름, 토큰을
점검합니다). 이는 로컬 점검이며 CI에는 포함되지 않습니다.

## 문서

| 문서 | 내용 |
| --- | --- |
| [빌드](docs/build.ko.md) | 프리셋, 컴파일러, 경로, 빌드 뒤의 점검, `bk_vk`의 옵션 |
| [Tenstorrent 러너](docs/tt-runner.ko.md) | 런처와 그 환경, 실행이 하는 일, 등록 필드 |
| [전력 상태와 측정 모드](docs/measurement.ko.md) | `power_state`, `comparable`, `--measure`, 두 백엔드의 비교 |
| [기기 명령](docs/device-commands.ko.md) | 명령이 기기를 사용하기 전에 기기를 점검하는 래퍼 |
| [분석 스크립트](docs/analysis-scripts.ko.md) | 기계어 코드, 프로파일, 기록된 시간의 표 |
| [op 변형 추가하기](docs/adding-a-variant.ko.md) | 백엔드별 파일과 등록, 테스트, 측정 |
| [하네스가 잡지 못하는 것(영어)](docs/harness-limits.md) | 각 점검의 한계와 그 근거가 되는 테스트나 파일 |
| [백로그(영어)](docs/backlog.md) | 알고 있으나 하지 않은 작업 |

## 디렉터리 구조

```text
basic-kernels/
├── CONTEXT.md                # 프로젝트 맥락: 설명은 최신으로 유지하고, 규칙은 소유자의 동의가 있을 때만 변경
├── README.md
├── README.ko.md              # README.md의 한국어 번역
├── THIRD_PARTY_NOTICES.md    # 복사한 서드파티 코드의 고지
├── CMakeLists.txt            # 옵션: BK_CUDA, BK_VULKAN, BK_TT (기본값은 모두 OFF)
├── CMakePresets.json         # 프리셋: ref-only, cuda, vulkan, tt, all
├── pyproject.toml            # ref/와 tests/용 uv 환경
├── .gitignore  .clang-format  .editorconfig
├── .github/workflows/ref.yml # CPU 전용 기준 구현 및 하네스 점검
├── cmake/                    # glslc 규칙, TT-Metalium 탐색
├── third_party/cnpy/         # C++용 .npy 읽기/쓰기 (vendored, MIT)
├── dataset/                  # MNIST .gz, scripts/fetch_mnist.sh로 받음 (gitignore 대상)
├── ref/
│   ├── dlfs/                 # 책 저장소의 common/에서 복사, 출처 헤더 포함
│   ├── model.py              # SimpleConvNet + Conv1 뒤의 ChannelBatchNorm
│   ├── gradcheck.py          # 수치 미분과 해석적 backward 비교, float64
│   ├── crosscheck_torch.py   # 독립 오라클, float64
│   ├── provisional.py        # 기준 구현 쪽 점검의 한계값 (잠정)
│   ├── case_spec.py          # op -> 케이스 목록 (shape, 파라미터), 배치는 인자
│   └── dump.py               # 고정 시드 -> cases/
├── cases/                    # 생성됨, gitignore 대상
├── out/                      # 러너 출력, gitignore 대상
├── common/include/bk/        # tensor.h, npy_io.h, case.h, timer.h, cli.h, registry.h, power_state.h
├── backends/
│   ├── cuda/   {kernels/, host/, runner.cu}              # -> bk_cuda
│   ├── vulkan/ {vk/, shaders/, host/, checks/, runner.cpp, busy.cpp}  # -> bk_vk
│   └── tt/     {kernels/, host/, checks/, launcher.cpp, runner.cpp, iterations.cpp, buffer.cpp, ...}  # -> bk_tt
├── bench/                    # 마이크로벤치마크: cuda/, vulkan/, tt/
├── docs/                     # 다음 줄의 여섯 문서에는 각각 한국어판 .ko.md가 있음
│   ├── build.md  tt-runner.md  measurement.md  device-commands.md  analysis-scripts.md  adding-a-variant.md
│   ├── harness-limits.md     # 하네스가 잡지 못하는 것
│   └── backlog.md            # 하지 않은 작업
├── tests/                    # conftest.py, tolerances.py, compare.py, test_*.py
├── notes/                    # op별 기록
└── scripts/
```

op04 CUDA는 저자의 cuda-kernels 저장소, 커밋 1a6ffdccacc89d811663a9493e8a0ecc7a21f099의 v4g2b에서 시작합니다. 이 저장소에
복사해 넣지는(vendored) 않았습니다.

`backends/tt/` 아래의 TT 커널과 그 호스트 파일은 [tt-metal](https://github.com/tenstorrent/tt-metal), 커밋
8b98410e730bb504fea43a88609756e34821d91d의 TT-Metalium 프로그래밍 예제(`tt_metal/programming_examples/`, 주로
`eltwise_binary`와 `eltwise_sfpu`)를 따릅니다. © 2025 Tenstorrent USA, Inc., Apache-2.0 라이선스입니다. `op00_saxpy`
파일들은 각각 어느 예제에서 파생했는지를 파일 머리에 적어 두었습니다.
