# 빌드

[English](build.md) | 한국어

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
