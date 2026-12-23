# basic-kernels

[English](README.md) | 한국어

basic-kernels는 [*Deep Learning from Scratch*, vol. 1](https://github.com/WegraLee/deep-learning-from-scratch)
(《밑바닥부터 시작하는 딥러닝》 1권)의 계층들을 세 백엔드(CUDA, Vulkan compute, Tenstorrent TT-Metalium)에서 손으로 작성한
커널로 구현하고, 각 op의 예측 비용, 측정 시간, 기계어 코드를 백엔드 사이에서 비교합니다. 커널을 둘러싼 하네스는 책의 코드에서
도출한 float64 NumPy 기준 구현과 모든 커널을 대조해 점검합니다. 하네스는 결정적 테스트 케이스를 생성하고, 각 백엔드를 하나의
러너 CLI로 실행하고, 백엔드별 허용 오차로 출력을 비교하고, 기기 쪽 타이머로 op 본체의 시간을 잽니다.

## 빌드

CMake 3.24 이상과 Ninja가 필요합니다. 프리셋은 C++ 컴파일러로 `clang++-20`을, CUDA 호스트 컴파일러로 `g++-12`를 사용합니다.
모든 백엔드는 기본적으로 꺼져 있으며, 각 configure 프리셋에는 같은 이름의 build 프리셋이 있습니다.

| 프리셋 | 백엔드 | 러너 |
| --- | --- | --- |
| `ref-only` | 없음 (GPU 툴체인 불필요) | — |
| `cuda` | CUDA | `bk_cuda` |
| `vulkan` | Vulkan | `bk_vk` |
| `tt` | TT-Metalium | `bk_tt` |
| `all` | CUDA, Vulkan, TT-Metalium | 셋 모두 |

```bash
cmake --preset <preset>
cmake --build --preset <preset>
```

러너는 `build/<preset>/bin/`에 생성됩니다. 머신별 경로는 환경 변수나 CMake 캐시 변수(예: `tt` 프리셋의 `TT_METAL_HOME`)에서
가져오며, 커밋된 파일에서 가져오는 일은 없습니다. `vulkan` 프리셋은 LunarG Vulkan SDK의 `glslc`로 셰이더를 컴파일합니다.
`VULKAN_SDK`를 SDK에서 머신의 아키텍처에 해당하는 디렉터리(`bin/`에 `glslc`가 들어 있는 디렉터리)로 설정하거나,
`-DVulkan_GLSLC_EXECUTABLE=<path of glslc>`를 전달하십시오. 빌드한 뒤 `ctest --preset cuda`는 CUDA 러너가 시작할 때 하는
레지스트리 점검을 실행하고, `ctest --preset vulkan`은 Vulkan 러너의 같은 점검을 실행하고 컴파일된 SPIR-V 모듈을 점검합니다.
둘 다 GPU를 사용하지 않습니다. `bk_vk`는 시스템의 Vulkan 헤더와 로더를 사용합니다(`bk_vk info`가 로더의 버전을 출력합니다).
`BK_VK_VALIDATION=1`이면 Vulkan 검증 레이어(validation layer)를 동기화 검증(synchronisation validation)과 함께 로드하며,
검증 메시지가 하나라도 나오면 실행은 종료 코드 1로 끝납니다. `bk_vk run ... --spec <id>=<value>`는 그 실행의 셰이더에
specialization constant를 설정합니다(어느 셰이더도 선언하지 않은 id는 오류입니다). 사용한 값은 `timing.json`의 `spec`에
기록됩니다. 셰이더의 storage buffer는 텐서의 첫 원소부터 텐서 뒤 가드 영역의 끝까지 바인딩됩니다(`backends/vulkan/op.h`).
따라서 끝을 막 지난 접근은 잡히지만 시작보다 앞선 접근은 잡히지 않으며(NVIDIA 드라이버 580.196.11에서는 버려집니다),
런타임 배열의 `length()`는 가드까지 세므로 원소 수는 push constant로 받습니다.

`tt` 프리셋은 다른 프로젝트들과 공유하는 TT-Metalium 체크아웃과 그 빌드를 읽기만 하며, 이를 빌드하거나 변경하는 일은 없습니다.
configure는 체크아웃을 `TT_METAL_HOME`에서 가져오고(캐시에는 `BK_TT_METAL_HOME`으로 보관합니다), 그
`build/`(`BK_TT_METAL_BUILD_DIR`)에 링크하며, 체크아웃이 하네스를 점검한 기준 커밋(`BK_TT_METAL_COMMIT`)에 있지 않으면
중단합니다. `build/tt/bin/bk_tt`는 TT 라이브러리를 링크하지 않는 작은 런처입니다. 런처는 TT 런타임의 환경을 설정하고 그다음에야
러너 `build/tt/libexec/libbk_tt_runner.so`(독립된 프로그램이 아니라 공유 라이브러리)를 로드합니다. TT 라이브러리가 초기화하는
동안 그 환경의 일부를 읽기 때문입니다. 런처는 모든 명령에 대해 다음 변수를 설정하며, 이미 값이 있으면 덮어씁니다.

| 변수 | 값 |
| --- | --- |
| `TRACY_ONLY_LOCALHOST`, `TRACY_NO_SYS_TRACE` | `1`: TT 라이브러리의 프로파일러 클라이언트(Tracy)가 TCP 리스너를 루프백에 바인딩하고 프로세스를 샘플링하지 않습니다 |
| `TT_METAL_CACHE` | `build/tt/tt-cache` (런타임이 컴파일하는 커널) |
| `TT_METAL_INSPECTOR`, `TT_METAL_INSPECTOR_RPC` | `0`: inspector 파일도 inspector 서버도 없습니다 |
| `TMPDIR` | `out/bk_tt_runtime/tmp` |
| `TT_METAL_PROFILER_DIR`, `TT_METAL_LOGS_PATH` | `run`: `out/bk_tt_runtime/runs/<pid>/tt_profiler`와 `.../logs`. 러너는 실행이 정상적으로 끝나면 이를 `<out>/tt_profiler`로 옮기고, 실패하면 삭제합니다. 다른 명령: `out/bk_tt_runtime/profiler`와 `.../logs` |
| `TT_LOGGER_FILE` | 모든 명령에서 `out/bk_tt_runtime/logs/tt_metal.log`: 로그를 남긴 마지막 명령에 대한 TT 라이브러리 자체의 로그입니다(이 로그는 기기를 여는 동안 시작되고, 기기를 열 수 없는 실행은 `--out`에 아무것도 쓰지 않으므로 `--out` 아래에 두지 않습니다) |
| `TT_METAL_SHM_TRACKING_DISABLED` | `1`: tt-smi가 카드의 메모리를 보는 데 쓰는 세그먼트를 `/dev/shm`에 만들지 않습니다 |
| `OMPI_MCA_btl`, `OMPI_MCA_shmem`, `HWLOC_COMPONENTS` | `self`, `mmap`, `-gl,-opencl`: TT 라이브러리가 기기를 열 때 시작하는 MPI가 TCP 리스너를 열지 않고, `/dev/shm`에 아무것도 쓰지 않으며, GPU 드라이버를 로드하지 않습니다 |
| `TT_METAL_RUNTIME_ROOT` | 설정되어 있지 않을 때, configure에서 정한 체크아웃 |

프로파일러 클라이언트는 로컬 네트워크에 자신을 알리기도 하며, 이 빌드에는 이를 끄는 런타임 스위치가 없습니다(컴파일 시점
스위치입니다). TT 라이브러리를 로드하는 모든 `bk_tt` 명령은 26바이트 UDP 데이터그램을 255.255.255.255의 포트 8086으로
보냅니다(Tracy의 탐색 브로드캐스트로, Tracy의 버전, 포트, 프로토콜 번호, 프로세스 id, 시작한 뒤 지난 초, 프로그램 이름
`bk_tt`가 담깁니다). 클라이언트가 시작할 때 하나, 프로세스가 실행되는 동안 약 3초마다 하나, 끝날 때 하나를 보냅니다(짧은
명령은 마지막 것만 보낼 수도 있습니다).

카드의 사용자 모드 드라이버(user mode driver)는 설계상 실행 뒤에도 파일을 남깁니다. `/dev/hugepages-1G`의 1 GiB hugepage
파일(카드의 호스트 메모리)과 `/dev/shm`의 잠금 파일 `TT_UMD_LOCK.*`입니다. 하네스는 이 파일들을 건드리지 않습니다. 카드를
사용하기 전에 `scripts/device_check.py tt`는 다음 중 하나이면 카드를 사용 중으로 봅니다. 드라이버의 칩
잠금(`TT_UMD_LOCK.CHIP_IN_USE_0_PCIe`, 프로세스가 카드를 열고 있는 동안 드라이버가 잡고 있습니다)이 어느 사용자의 것이든 살아
있는 보유자를 가리킬 때, 이 사용자의 프로세스가 `/dev/tenstorrent/*`를 열고 있을 때, 또는 드라이버의 파일이 차지하는 것보다 많은
1 GiB hugepage가 사용 중일 때입니다. 이 점검은 잠금 파일을 읽기만 합니다.

런처는 다음 경우에 TT 라이브러리를 하나도 로드하지 않은 상태에서 시작을 거부합니다. `TT_METAL_TDP_LIMIT_WATTS`가
설정되어 있을 때(이 변수가 있으면 런타임이 카드의 전력 제한을 바꾸고, 이는 칩을 리셋할 때까지 유지됩니다),
`TT_METAL_RUNTIME_ROOT`가 configure에서 정한 체크아웃이 아닌 다른 디렉터리를 가리킬 때, 체크아웃에 `runtime/sfpi`가 없을
때입니다. `bk_tt describe [<op> --variant <v>]`는 변형의 등록이 기기 텐서에 대해 정한 내용(math fidelity, 포맷, 뷰, 패딩
값: `backends/tt/op.h`)을 기기 없이 출력하며, 테스트는 여기에서 포맷을 읽습니다. `bk_tt info`는 카드를 열어 아키텍처,
현재 AI 클럭, 그리드, DRAM 채널과 크기를 출력합니다. stub의 실행을 제외한 모든 실행은 카드를 사용합니다. 각 텐서는 자기
타일들로 된 DRAM 버퍼에 놓이고(등록된 포맷, 뷰, 패딩 값을 따릅니다. 러너 자체의 종류에서는 Float32,
`passthrough_bf16`이면 Float16_b이고, 레이블은 Int32입니다), 그 앞뒤에 가드 페이지가 있습니다(`backends/tt/buffer.h`).
커널의 호스트 파일은 프로그램을 한 번만 빌드합니다(`backends/tt/op.h`, `OpCtx`). 매 반복은 호스트에서 출력을 복원하고
포이즌 값으로 채운 뒤, 프로그램들을 큐에 넣고 끝나기를 기다립니다. 반복의 시간은 기기 프로파일러로
잽니다(`tt_device_profiler`: 프로그램들의 커널 소요 시간의 합, `backends/tt/iterations.h`). `TT_METAL_DPRINT*`나
`TT_METAL_WATCHER*` 변수가 설정되어 있으면 커널의 실행은 기기를 열기 전에 거부됩니다. 프로그램 수와 launch 횟수의 곱이
1000을 넘거나 compute 커널의 math fidelity가 등록된 것과 다르면 첫 launch 전에 거부됩니다. TT 런타임의 컴파일러들이 내는
메시지(캐시가 비어 있을 때 기기를 열면서 빌드하는 펌웨어의 것과 커널의 것)는 stderr가 아니라 `compile.log`로 갑니다.
위치는 그 실행의 `tt_profiler/logs/`이며, 다른 명령에서는 `out/bk_tt_runtime/profiler/logs/`입니다. 빌드가 실패하면
명령은 종료 코드 1로 끝나면서 컴파일러의 첫 오류를 담은 한
줄(`the kernels did not build: <file>:<line>: error: <message>`, 파일은 커널 디렉터리 기준 상대 경로)과, 컴파일러들이 낸
메시지 전부가 담긴 `out/bk_tt_runtime/logs/compile.log`의 경로를 출력합니다. bk_tt의 `timing.json`에는 `measure`도
`power_state`도 없습니다. 빌드한 뒤 `ctest --preset tt`는 레지스트리의 시작 점검, 런처의 점검, 가드 규칙, 그리고 호스트
레이아웃을 TT-Metalium 자체의 tilize 및 bfloat16 변환과 비교하는 점검을 기기 없이 실행합니다.

TT 커널 변형은 호스트 파일에서 등록합니다(자세한 내용은 `backends/tt/op.h`에 있습니다).

```cpp
BK_REGISTER_TT(op02_softmax_ce, rowmax, build,
               {.precision = "bf16", .deterministic = true, .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
                .format = tt::DataFormat::Float16_b, .formats = {{"t", tt::DataFormat::Int32}},
                .view = bk::tt::View::LastTwo, .padding = {{"x", -INFINITY}}});
```

| 필드 | 의미 | 기본값 |
| --- | --- | --- |
| `.precision`, `.deterministic` | `.deterministic`은 다른 백엔드와 같습니다. `.precision`은 `list`가 보여 주는 값이며, 텐서 중 하나라도 `Float16_b`이면 `bf16`, 그렇지 않으면 `fp32`여야 합니다(다르게 표시된 변형의 테스트는 실패합니다). 이 값은 출력의 허용 오차 키가 아닙니다. 각 출력은 자기 포맷의 표로 판정합니다. `Float32`는 `tt/fp32/det`, `Float16_b`는 `tt/bf16/det`입니다 | 필수 |
| `.math_fidelity` | `LoFi`, `HiFi2`, `HiFi3`, `HiFi4` 중 하나이며, compute 커널의 `ComputeConfig`에 전달됩니다 | 필수 (`ComputeConfig` 자체의 기본값을 쓰는 일은 없습니다) |
| `.format` | float32 텐서의 기기 포맷: `Float32` 또는 `Float16_b` (하네스는 `Float16_b` 입력을 bfloat16으로 반올림하고 그 입력으로 기준값을 다시 계산합니다) | 필수 |
| `.formats` | 텐서별 포맷: `Float32` 또는 `Float16_b`, int32 텐서는 `Int32` | 없음. int32 텐서는 `Int32`입니다 |
| `.view` | 텐서를 32x32 타일로 자르는 방식: `LastTwo` (행렬의 배치로 보고 마지막 두 차원을 자름) 또는 `Flat` (앞쪽 차원들을 행으로 접은 하나의 행렬) | `LastTwo` |
| `.padding` | 텐서의 패딩 원소 값. 그 포맷에서 정확히 표현되어야 합니다(`-inf`와 `inf`는 되고 NaN은 안 됩니다) | 0 |

`LastTwo`에서 (B, 30, 24, 24) 텐서는 (n, c) 평면마다 타일 하나를 쓰며, 24 x 24에서 32 x 32로 패딩됩니다(B = 100이면 타일
3000개). `Flat`에서는 32열로 패딩된 (B·720, 24) 행렬이 되므로, 타일 하나에 연속된 이미지 행 32개가 들어가고 평면들이 타일을
공유합니다(타일 2250개). 패딩 값은 커널이 패딩을 읽는 곳에서 중요합니다. op02_softmax_ce의 x (B, 10)에 대한 행 최댓값은
행마다 패딩 열 22개를 읽으며, 로짓이 음수인 행을 위해 이 패딩은 0이 아니라 `-inf`여야 합니다. 이 규칙을 어기는 등록은 러너를 시작
시점에 멈춥니다(종료 코드 1, 등록마다 한 줄). 케이스가 있어야 판단할 수 있는 것(케이스에 없는 텐서, dtype에 맞지 않는 포맷,
입력이 아닌 패딩 이름, 케이스의 포맷과 모순되는 precision)은 기기를 쓰기 전에 실행을 끝냅니다. `Float32` 텐서가 float32로
계산되는 것은 compute 커널의 `ComputeConfig`에 `fp32_dest_acc_en = true`가 있고, 그 텐서의 circular buffer에 대해
`unpack_to_dest_mode`에 `UnpackToDestFp32`가 있을 때뿐입니다. 이것들이 없으면 피연산자가 유효숫자 비트를
잃습니다(`backends/tt/op.h`, "A Float32 tensor computed in float32").

시간을 재는 `bk_cuda`나 `bk_vk`의 실행은 카드의 상태를 `timing.json`에 기록합니다(`power_state`, 드라이버가 제공하는
NVML로 읽습니다. `common/include/bk/power_state.h`). 기록하는 것은 시간을 재는 첫 launch 전의 표본과 마지막 launch 뒤의
표본의 pstate, 메모리 클럭, SM 클럭, 각 표본이 이 실행이 시작된 뒤의 상태를 보여 줄 만큼 늦게(러너가 읽기 시작한 지 1초
뒤) 읽혔는지 여부, 그리고 그렇게 늦게 읽힌 표본들에 걸친 최저 클럭과 최고 클럭입니다. `comparable`은 시간을 재는
launch들에서 읽은 모든 표본이 그만큼 늦게 읽혔고 메모리 클럭이 카드 최대 메모리 클럭의 0.97 이상일 때 참입니다. 이는
CUDA 프로세스가 머무는 상태입니다. `comparable`이 보증하는 것은 메모리 클럭이지 코어 클럭이 아닙니다. 산술 연산에 묶인
커널은 둘 다 비교 가능한 두 백엔드에서도 서로 다른 시간이 나올 수 있습니다. 짧은 하락도 배제하지 못합니다. NVML의 값은
약 0.5초마다만 갱신되므로, 표본 사이에서든 한 표본 안에서든 갱신 한 번보다 짧게 낮은 상태로 떨어진 것은 보이지 않으며,
그런 실행도 비교 가능으로 기록될 수 있습니다. `comparable`은 시간에 대한 자격을 나타낼 뿐이며, 어떤 테스트 판정도 이
값에 의존하지 않습니다.

`bk_cuda run ... --measure`와 `bk_vk run ... --measure`는 측정 모드를 켭니다. `timing.json`은 이를 `measure`로 기록하고,
이 모드가 한 일을 `power_state`에 기록합니다. 시간을 재는 첫 launch 전에, 새 표본이 그 상태를 보일 때까지 최대 6초의
준비 구간을 둡니다(`bk_cuda`: 시간 기준 워밍업, 즉 op 자체의 추가 launch. `bk_vk`: 두 번째 큐에서 하는 자체 복사이며,
launch 사이에도 계속합니다). 이는 모두 시간을 재는 구간 밖에서 이루어지므로, 측정 모드의 실행은 더 오래 걸립니다.
`bk_cuda`는 약 1초, `bk_vk`는 3~5초입니다. 측정 모드의 실행은 시간을 재는 첫 launch 전과 마지막 launch 뒤에 카드에 있는
프로세스도 기록합니다(`processes_before`, `processes_after`: 각 프로세스의 이름, 종류, 메모리. 러너 자신의 프로세스는
뺍니다). 이 실행은 다음 세 가지 중 하나라도 있으면 비교 가능하지 않습니다. 시간을 재는 launch에서 메모리 클럭이 최대의
0.97 미만인 경우, 시간을 재는 launch의 표본이 관측되지 않은 경우, 기본 허용 프로세스(baseline)인 graphics 종류의
`Xorg`와 `gnome-shell` 외에 다른 프로세스가 카드에 있는 경우입니다(`processes_reason`이 그 프로세스의 이름을 대거나,
목록을 읽지 못한 이유를 알려 줍니다). 이 baseline은 정확성 실행이 카드를 함께 써도 되는 디스플레이 계열보다
좁습니다(아래 "기기 명령"). 시간을 재지 않는 실행(`passthrough`, `passthrough_bf16`, `zeros`, `--selftest skip-op`인
모든 종류)에서 `--measure`는 받아들여지지만 아무 일도 하지 않으며, 그 `timing.json`에는 `measure`가 없습니다.
`--measure`가 없으면(기본값이며, 테스트의 모든 정확성 실행이 이에 해당합니다) 러너는 요청받은 launch만 합니다. 이때 첫
표본들이 시작 후 1초 안에 읽히므로, 그런 실행은 대부분 비교 가능하지 않습니다. `scripts/timer_check.py`는 측정 모드로
실행하며, 각 수치 옆에 그 상태를 코어 클럭 및 카드에 있는 프로세스와 함께 보여 줍니다. 백엔드 두 개를 주면 큰 성능
케이스 `n4x`에서만 비교하며, 쌍을 두 순서로 모두 측정합니다(실행 여섯 번: A n1x, A n4x, B n4x, B n1x, B n4x, A n4x). 두
비율을 모두 보여 주고 평균은 결코 보여 주지 않으며, 두 비율이 5 % 넘게 차이 나면 순서 줄에 표시합니다. 큰 성능 케이스는
목록이 아니라 `scripts/timer_check.py`의 이름 하나 `LARGE_CASE`(`n4x`)입니다. 다른 케이스에서 비교하려면 그 이름과
스크립트가 하는 실행들(`schedule`, `prepare_backend`, `prepare_own`)을 바꿉니다.

## 기기 명령

RTX 3090이나 Tenstorrent 카드를 사용하는 모든 명령(하드웨어 러너를 쓰는 테스트 세션, 러너의 `run`이나 `info`,
`scripts/timer_check.py`, `scripts/profile_cuda.sh`, `scripts/profile_tt.py`)은 `scripts/with_device.py`를 통해 시작합니다.
기기를 열지 않는 명령은 그대로 시작합니다. `ctest --preset cuda`, `vulkan`, `tt`(러너의 `list`, `bk_tt describe`, 점검
프로그램, SPIR-V 도구, 컴파일 한 번. 이들의 어느 프로세스도 기기 파일을 열지 않습니다), CPU 전용 점검(아래),
`scripts/sass_dump.sh`, `scripts/tt_disasm.sh`, `scripts/timing_table.py`가 그렇습니다. 래퍼는 지정한 백엔드(쉼표로 구분)에
대해 `scripts/device_check.py`의 읽기 전용 점검을 실행하고, 모두 사용 가능할 때만 명령을 시작합니다. 그렇지 않으면 점검 결과를
출력하고 명령을 시작하지 않은 채 종료 코드 75로 끝납니다. 래퍼는 셸의 `&&`나 파이프를 거치지 않고 스스로 판단하며, 명령의 종료
상태를 자신의 종료 상태로 삼습니다.

```bash
uv run python scripts/with_device.py cuda -- uv run pytest --backends=cuda
uv run python scripts/with_device.py cuda,vk,tt -- uv run pytest     # 기본 백엔드는 모든 기기를 사용합니다
uv run python scripts/with_device.py vk --wait 30 -- uv run python scripts/timer_check.py vk
```

명령은 `--` 뒤에 씁니다. 점검을 받는 명령은 그것뿐입니다. 래퍼를 파이프라인으로 감싸면 래퍼의 판정이 사라집니다.
`with_device.py … | head && cmd`에서 셸은 `head`의 상태를 읽으므로, 래퍼가 종료 코드 75로 끝났어도 `cmd`가 실행됩니다. 래퍼
뒤에 이어 붙인 명령은 점검을 받은 명령이 아닙니다. `with_device.py … && cmd`에서 셸은 75이면 멈추지만, 점검이 통과한 뒤에는
래퍼의 명령이 끝나면 `cmd`가 자체 점검 없이 시작됩니다. `--wait MINUTES`는 기기가 비거나 그 시간이 지날 때까지 30초마다(`--poll`)
다시 점검합니다. 이러한 실행에서 RTX 3090은 그 위에 있는 프로세스가 데스크톱의 것, 즉 디스플레이 계열인 `Xorg`, `gnome-shell`,
`rustdesk`뿐일 때(graphics든 compute든 상관없으며, 실행 파일의 이름으로 대조합니다) 비어 있는 것으로 봅니다. p150a는 칩 잠금이
비어 있고 사용 중인 핸들이나 추가 hugepage가 없을 때 비어 있는 것으로 봅니다(위 "빌드"). 한계가 두 가지 있습니다.
지정하지 않은 백엔드를 여는 명령은 그 백엔드에 대해 점검을 받지 않습니다. 또 래퍼는 잠금을 잡지 않으므로, 함께 시작한 두
호출이 모두 통과할 수 있습니다(점검은 그 순간에 대한 것입니다). 테스트 세션도 첫 러너가 시작하기 직전에 한 번 점검하며,
사용할 수 없는 기기가 있으면 중단합니다(종료 코드 2). `scripts/timer_check.py`는 몇 분 간격으로 이어지는 자신의 실행마다
그 전에 다시 점검하며, 그 자체도 다른 모든 기기 명령처럼 래퍼를 통해 시작합니다.

## 분석 스크립트

`scripts/sass_dump.sh [--build-dir DIR] [NAME]`은 `bk_cuda`의 커널들의 기계어 코드(SASS)를 `cuobjdump -sass`로
출력합니다. 각 커널은 자기 `Function :` 줄부터 출력하며, `NAME`을 주면 이름에 `NAME`이 들어 있는 커널만 출력합니다.
프로그램을 읽기만 하고 기기를 열지 않습니다. `scripts/profile_cuda.sh`는 `bk_cuda`의 커널 변형 실행 한
번(`--warmup 0 --iters 1`, 그 실행이 launch하는 모든 커널)을 Nsight Compute로 프로파일링하며, 기기 명령입니다.

```bash
uv run python scripts/with_device.py cuda --wait 30 -- scripts/profile_cuda.sh op00_saxpy naive cases/op00_saxpy/n1x
```

기본적으로 `ncu --clock-control none`("Don't lock clocks")을 실행하며, 이는 클럭 설정을 전혀 바꾸지 않습니다. ncu 자체의 기본값인
`base`는 프로파일링하는 동안 GPU 클럭을 고정합니다. `--clock-control base`를 주면 그 값을 대신 전달합니다. 이는 사용자의 선택이며,
그 실행 동안 GPU의 클럭 상태를 바꿉니다. 그 밖의 값은 모두 사용법 오류(종료 코드 2)이며, ncu의 `reset`("Reset GPU clocks and
exit")도 프로파일링 모드가 아니므로 여기에 포함됩니다. 스크립트는 사용한 값을 출력하고, `base`이면 ncu가 이 실행에서 GPU의 클럭
상태를 바꾼다는 줄도 출력합니다. 보고서, 실행의 출력, ncu의 로그와 임시 파일은 `out/profile_cuda/<op>/<variant>/<case>/`에
저장됩니다. 이 실행의 `timing.json`은 ncu의 커널 리플레이(kernel replay) 아래에서 얻은 것이므로 비교할 시간이 아닙니다.

`uv run python scripts/profile_tt.py [--build-dir DIR] [--out-dir DIR] [--warmup N] [--iters N] OP VARIANT CASE_DIR`은
시간을 재는 `bk_tt` 커널 변형 실행을 한 번 하고(기본값은 러너의 워밍업 launch 10회와 시간을 재는 launch 100회입니다),
기기 프로파일러가 남긴 그 실행의 기록을 요약합니다. 기기 명령입니다.

```bash
uv run python scripts/with_device.py tt --wait 30 -- uv run python scripts/profile_tt.py op00_saxpy naive cases/op00_saxpy/n1x
```

이 스크립트는 실행 직전에 카드를 다시 점검하며, `Float16_b` 입력이 있는 변형은 테스트와 마찬가지로 `CASE_DIR`의 파생
케이스(`ref/bf16_case.py`)로 실행합니다. 출력하는 것은 다음과 같습니다. 실행한 케이스, 칩 주파수(프로파일러 로그의
`CHIP_FREQ[MHz]`), 프로그램(기록의 `GLOBAL CALL COUNT`)마다 워밍업 launch와 시간을 재는 launch의 횟수, 그리고 시간을
재는 launch들에 걸친 `DEVICE KERNEL DURATION [ns]`와 각 RISC 자체 열의 최솟값 / 중앙값 / 최댓값입니다. 또한 시간을 재는
launch마다 프로그램들에 걸친 합을 1e6으로 나눈 값이 그 실행의 `timing.json`에 있는 `iters_ms`의 해당 값, 즉 TT 기기
시간과 정확히 같은지도 출력합니다(하나라도 다르면 종료 코드 1). 실행의 출력, 프로파일러 기록(`run/tt_profiler/.logs/`),
`bk_tt`가 출력한 내용, 파생 케이스는 `out/profile_tt/<op>/<variant>/<case>/`에 저장됩니다. `profile_cuda.sh`와
마찬가지로 스크립트가 자기 것으로 표시해 두는 디렉터리입니다. `bk_tt`에는 측정 모드가 없으며, 이 실행은 기록을 읽기 위한
것이지 비교할 시간을 얻기 위한 것이 아닙니다.

`scripts/tt_disasm.sh [--build-dir DIR] KERNEL`은 TT compute 커널의 기계어 코드를 세 TRISC 프로세서(trisc0은 언팩, trisc1은
수학 연산, trisc2는 팩을 맡습니다)에 대해 출력합니다. `KERNEL`은 소스 파일의 이름에서 확장자를 뺀
부분입니다(`op00_saxpy_naive`). 빌드의 커널
캐시(`build/tt/tt-cache/tt-metal-cache<build key>/kernels/<KERNEL>/<kernel hash>/trisc<N>/`)에 있는 그 커널의 각
`trisc<N>.elf.xip.elf`(TT 런타임이 코어에 로드하는 그대로의 ELF)를 `bk_tt`가 사용하는 TT-Metalium 루트에 있는 SFPI 툴체인의
`riscv-tt-elf-objdump -d`로 디스어셈블하며, 이 도구는 Tensix 명령어와 SFPU 명령어를 해독합니다. 파일을 읽기만 하고 기기를 열지
않습니다. 커널은 어떤 실행이 처음 사용할 때 컴파일되므로, 새 빌드에서는 먼저 `scripts/profile_tt.py`(또는 테스트)를 실행하십시오.
커널은 `build/tt/tt-cache`에 컴파일되며, 홈 디렉터리에 있는 TT 런타임의 기본 캐시에 컴파일되는 일은 없습니다.

`uv run python scripts/timing_table.py [DIR]`은 `DIR`(기본값 `out/`) 아래의 모든 `timing.json`을 탭으로 구분한 표 하나로 모으며,
파일마다 기록된 그대로 한 행을 씁니다. 빠지는 실행은 없고, 시간을 반올림하거나 평균 내지 않으며, `measure`와 `comparable`은 적힌
그대로 보여 주고(파일에 없으면 `-`), 두 실행을 비교하는 수치는 없습니다. 백엔드 비교는 `scripts/timer_check.py`로만 합니다. 이
스크립트는 파일을 읽기만 하며, 읽을 수 없는 파일이 있으면 종료 코드 1로 끝납니다(그 파일의 행에 이유가 나옵니다).

## op 변형 추가하기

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

### CUDA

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

### Vulkan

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

### Tenstorrent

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

  필수: 빌드 함수, `.precision`, `.deterministic`, `.math_fidelity`, `.format`. 선택: `.formats`, `.view`, `.padding`(위 "빌드"
  아래의 표. 모든 점검은 `backends/tt/op.h`에 있습니다). 비결정적 TT 변형을 위한 허용 오차 키는 아직 없으므로,
  `.deterministic = false`로 등록한 변형은 테스트에 실패합니다. `host/` 바로 아래의 모든 `.cpp`는 러너 라이브러리로 빌드됩니다.
  `cmake --build --preset tt`를 실행한 뒤 `build/tt/bin/bk_tt list`와
  `build/tt/bin/bk_tt describe op00_saxpy --variant naive`를 실행합니다(기기 없음).

### 테스트, 측정, 기계어 코드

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
프로파일: `scripts/profile_cuda.sh OP VARIANT CASE_DIR`과 `scripts/profile_tt.py OP VARIANT CASE_DIR`을 씁니다(위). Vulkan용
프로파일링 스크립트는 없습니다. 기계어 코드: `scripts/sass_dump.sh NAME`(이름에 `NAME`이 들어 있는 CUDA 커널)과
`scripts/tt_disasm.sh KERNEL`(확장자를 뺀 파일 이름으로 지정한 compute 커널. 어떤 실행이 그 커널을 컴파일한 뒤에 씁니다)을
씁니다. Vulkan에서는 `spirv-dis build/vulkan/backends/vulkan/shaders/<shader>.spv`가 빌드가 만든 SPIR-V를 보여
줍니다(`ctest --preset vulkan`의 점검은 SDK의 `spirv-dis`를 사용합니다). 드라이버가 SPIR-V에서 컴파일하는 기계어 코드를 보여 주는
스크립트는 여기에 없습니다.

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
├── docs/                     # harness-limits.md: 하네스가 잡지 못하는 것, backlog.md: 하지 않은 작업
├── tests/                    # conftest.py, tolerances.py, compare.py, test_*.py
├── notes/                    # op별 기록
└── scripts/
```

op04 CUDA는 저자의 cuda-kernels 저장소, 커밋 1a6ffdccacc89d811663a9493e8a0ecc7a21f099의 v4g2b에서 시작합니다. 이 저장소에
복사해 넣지는(vendored) 않았습니다.

역할 분담: 하네스는 에이전트가 만들고 사람이 검증했으며, 커널은 손으로 작성합니다.

op별 커널과 launch 설정(`kernels/`, `shaders/`, `host/`의 op별 파일), `bench/`의 마이크로벤치마크, `notes/`의 기록은
손으로 작성합니다. 그 밖의 모든 것은 검증 및 시간 측정 하네스이며, `op00_saxpy`는 모든 백엔드에 있는 하네스의 엔드투엔드
예제 op입니다.
