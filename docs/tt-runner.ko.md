# Tenstorrent 러너

[English](tt-runner.md) | 한국어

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
