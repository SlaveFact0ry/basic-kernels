# basic-kernels — 에이전트 작업 컨텍스트

이 저장소는 『밑바닥부터 시작하는 딥러닝 1』의 op를 CUDA·Vulkan·TT(Tenstorrent p150a) 세 백엔드로 직접 구현하고, 같은 op의 예측·실측·기계어를 백엔드끼리 비교하는 프로젝트입니다. 공개 포트폴리오로 쓸 예정입니다.

**역할 분담**

- **사람**: op 커널과, 커널을 띄우는 op별 호스트 설정을 씁니다.
- **에이전트(당신)**: 저장소를 세팅하고, 커널을 검증·측정하는 하네스를 만듭니다. 하네스는 레퍼런스, 케이스 생성, 러너 골격, Vulkan 호스트 래퍼, 테스트, 스크립트입니다.

하네스는 커널의 합격·불합격을 판정하는 도구입니다. 하네스가 틀리면 모든 결과가 함께 틀립니다. 그래서 단계마다 하네스 자체를 검증하고, 결과를 보고한 뒤 멈춥니다.

이 파일은 저장소 루트에 `CONTEXT.md`로 둡니다. §1 밖의 서술 문장은 단계 끝에 한 커밋으로 현재 구현에 맞추고 그 diff를 보고서에 싣습니다. §1과 그 밖의 규칙 문장은 사람에게 먼저 묻고 승인을 받은 뒤에만 고칩니다.

---

## 1. 절대 규칙

1. **아래 항목은 쓰지 않습니다.** 사람이 맡은 부분입니다. 해당 자리에는 종료 코드 2("not implemented")를 내는 등록된 스텁만 둡니다.
   - op 커널: `.cu` 커널, `.comp` 셰이더, TT의 compute·dataflow 커널
   - 마이크로벤치마크 커널(`bench/`)
   - op별 호스트 실행 설정
     - CUDA: grid·block 크기, 공유 메모리 크기
     - Vulkan: 디스패치를 몇 번으로 나눌지, 배리어를 어디에 둘지, 워크그룹 크기
     - TT: CB 크기, 코어 범위, 런타임 인자, 커널 배치, 등록의 텐서별 형식(`.format`·`.formats`), math fidelity(`.math_fidelity`), 보기(`.view`), 패딩 값(`.padding`)
   - **예외는 `op00_saxpy` 하나입니다.** 하네스 점검용 op이며 학습 대상이 아닙니다. 세 백엔드 모두 에이전트가 커널과 호스트 설정까지 씁니다(§5). `backends/*/checks/`의 검사용 셰이더·커널과 변형은 op 커널이 아니라 하네스 점검용이므로 에이전트가 씁니다(§3).
2. **허용 오차 값을 확정하지 않습니다.** 커널 출력과 기대 출력을 비교하는 임시값은 `tests/tolerances.py`의 `PROVISIONAL` 블록 안에만 두고, 레퍼런스 쪽 검사(수치 미분 검사, PyTorch 대조, fp32 기대 출력 검사)의 한도는 `ref/provisional.py` 한 파일에만 둡니다. 둘 다 임시값입니다. 값마다 근거와, 그 근거를 다시 내는 명령(근거가 산술이면 그 식)을 주석으로 적어 보고합니다. 변형별 예외 한도(override)에는 명령 대신 이유를 적습니다(§8).
3. **아래 미정 사항은 결정하지 않습니다.** 하네스는 이 사항들을 인자로 받게 만듭니다. 이와 달리 TT의 Adam은 p, m, v를 float32로 둡니다(결정된 사항). `tests/tolerances.py`의 `TT_BF16`에 있는 Adam 항목은 이 구성이 아닌 경우, 곧 모든 텐서를 bfloat16으로 둔 경우를 판정하는 임시 값일 뿐입니다.
   - 학습 배치 크기: 100과 128 모두 덤프할 수 있어야 합니다.
   - CUDA 순전파 GEMM의 경계 처리 방식(패딩 또는 경계 가드)
   - `int_*` op(통합 학습용)를 누가 쓸지
   - 저장소 라이선스
4. **레퍼런스는 정답 기준입니다.** 책 코드의 수식 의미는 §4에 적은 변경 외에는 바꾸지 않습니다. S1이 승인된 뒤 `ref/dlfs/`를 고쳐야 하면 먼저 묻습니다.
5. **조용한 통과를 금지합니다.** 러너나 케이스가 없어서 건너뛴 테스트는 기본적으로 실패입니다. 구현되지 않은 커널은 통과가 아니라 xfail로 보고합니다. 사유를 보이는 skip은 다음 경우에만 둡니다: `--allow-missing-backend`를 준 세션에서 러너나 케이스가 없을 때; 그 백엔드에 뜻이 없거나 그 백엔드에서 만들 수 없는 테스트(다른 백엔드 전용 테스트, `NOT_ON_VK`·`NOT_ON_TT`); 러너가 그 테스트가 볼 변형(커널, stub)을 등록하지 않았을 때; 고정한 측정값과 정확히 비교하는 테스트의 환경이 측정 때와 다를 때; 시험의 전제를 이 실행에서 만들 수 없을 때(저장소 밖 디렉터리, root가 아닌 사용자, `resource` 모듈); 측정 모드를 보는 시험에서 카드에 그래픽 전용 `Xorg`·`gnome-shell` 밖의 프로세스가 있을 때(그 실행은 바르게 비교 불가로 기록됨); 분석 스크립트를 실제 빌드에 돌리는 시험에 그 빌드나 도구(`build/cuda/bin/bk_cuda`와 `cuobjdump`, TT 커널 캐시의 `op00_saxpy_naive`)가 없을 때(§8).
6. **API를 지어내지 않습니다.** tt-metal과 Vulkan-Hpp API가 확실하지 않으면 설치된 소스·헤더를 grep해서 확인합니다. 모든 코드는 이 머신에서 실제로 빌드하고 실행해 확인합니다.
7. **시스템과 공유 자원을 건드리지 않습니다.**
   - 드라이버, 커널 모듈, apt 저장소 설정은 바꾸지 않습니다. `sudo`가 필요한 일은 먼저 묻습니다.
   - tt-metal 빌드는 다른 프로젝트와 공유합니다. 다시 빌드하거나 체크아웃을 옮기지 않습니다.
   - 3090과 p150a는 다른 작업도 씁니다. 기기를 쓰는 모든 명령(하드웨어 러너가 있는 테스트 세션, 러너의 `run`·`info`, 기기를 쓰는 스크립트)은 `scripts/with_device.py`로만 실행합니다. 래퍼가 `scripts/device_check.py`의 점검을 스스로 돌려, 이름을 준 백엔드가 모두 사용 가능할 때만 명령을 시작합니다. 점검과 명령을 셸의 `&&`나 파이프로 잇지 않습니다.
   - 정확성 실행은 3090에서는 카드의 모든 프로세스가 화면 계열(`Xorg`, `gnome-shell`, `rustdesk`, 종류 무관, 실행 파일 이름이 정확히 같은 것)일 때, p150a에서는 드라이버의 칩 잠금을 쥔 프로세스가 없고(사용자 무관), 이 사용자의 프로세스가 기기 노드를 열고 있지 않고, 드라이버의 파일 밖에서 쓰이거나 예약된 1 GiB hugepage가 없을 때만 합니다. 그 밖의 프로세스나 이름을 읽을 수 없는 프로세스가 있거나 상태를 읽을 수 없으면 사용 중으로 봅니다.
   - 타이머 점검(`scripts/timer_check.py`)과 측정 모드(`--measure`)의 실행은 카드가 비어 있을 때만 돌립니다(3090에서는 그래픽 전용 `Xorg`·`gnome-shell` 말고는 프로세스가 없을 때). 래퍼는 이것을 판정하지 않고 정확성 실행의 규칙만 봅니다. 측정 모드의 실행은 측정 전후 카드의 프로세스 목록(이름, 종류, 메모리)을 `timing.json`에 기록하고, 그래픽 전용 `Xorg`·`gnome-shell` 밖의 프로세스가 하나라도 있거나 목록을 읽지 못하면 `comparable`을 false로 둡니다.
   - 사용 중이거나 확인할 수 없으면 기다리거나 묻고, 점검을 건너뛰거나 우회하지 않습니다. 점검은 그 순간의 것이라 명령이 도는 동안 카드를 잡는 프로세스는 보지 못합니다.
   - 카드 리셋(`tt-smi -r` 등)은 하지 않고, 이상이 보이면 리셋 없이 보고합니다. 에이전트는 카드의 전력·클록 설정을 바꾸지 않습니다. `scripts/profile_cuda.sh`의 기본은 `--clock-control none`이고, 다른 값은 사람이 옵션으로 고릅니다.
   - 받아들인 사실(설계상 남거나 끌 수 없는 것): `bk_tt`가 TT 라이브러리를 불러오는 명령마다 Tracy 클라이언트가 로컬 네트워크에 UDP 브로드캐스트(255.255.255.255, 포트 8086)를 보내며, 이 빌드에서는 컴파일 때만 끌 수 있습니다. TT 사용자 모드 드라이버는 실행 뒤에도 `/dev/hugepages-1G`의 1 GiB hugepage 파일과 `/dev/shm`의 잠금 파일 `TT_UMD_LOCK.*`을 남깁니다. 측정 모드에서 `bk_vk`의 busy 일(`backends/vulkan/busy.h`)은 vk 실행 동안 카드를 더 높은 메모리 클록 상태에 둡니다. 카드 설정을 프로세스가 끝난 뒤까지 바꾸는 `TT_METAL_TDP_LIMIT_WATTS`는 `bk_tt`의 시작 프로그램이 거부합니다.
8. **git은 로컬 커밋까지만 합니다.** 원격 저장소 생성, `git push`, `git config` 변경은 하지 않습니다. 커밋 메시지는 `setup: ...`(S0) 또는 `harness: S<n> ...` 형식입니다.
9. **단계마다 멈춥니다.** 각 단계를 마치면 커밋하고, §10 형식으로 보고한 뒤 승인을 기다립니다.
10. **사람 소유 파일은 수정하지 않습니다.** `notes/`, `bench/`, 그리고 사람이 쓴 커널·호스트 설정 파일입니다.
11. **공개될 저장소입니다.** 절대 경로, 사용자 이름, 호스트 이름, 토큰을 커밋에 넣지 않습니다. 머신별 경로는 환경 변수나 CMake 캐시 변수로 받습니다.

## 2. 환경

아래는 알려진 사실입니다. S0에서 실제 값을 확인해 보고합니다.

- **머신**: Ubuntu 22.04, 커널 6.8. RTX 3090(sm_86)과 Tenstorrent p150a가 같은 본체에 있습니다. 사람은 SSH로 접속합니다.
- **NVIDIA**: 드라이버 580 open 커널 모듈, CUDA 12.4 툴킷(`scripts/profile_cuda.sh`가 쓰는 Nsight Compute `ncu` 포함). apt의 NVIDIA 저장소 우선순위는 핀되어 있습니다.
- **Vulkan**: 3090에서 실행합니다. Vulkan 1.3, `vulkan_raii.hpp`(Vulkan-Hpp), `glslc`, `VK_LAYER_KHRONOS_validation`이 필요합니다. Ubuntu 22.04의 apt 패키지에는 `glslc`가 없어서, 사람이 준비한 Vulkan SDK의 `glslc`를 환경 변수 `VULKAN_SDK`로 받습니다. C++ 헤더·로더와 validation 레이어는 시스템 패키지(1.3.204)의 것을 씁니다. 기본 CMake는 3.22입니다. 부족한 것은 설치하지 말고 보고합니다.
- **TT-Metalium**: tt-vggt 포크가 쓰는 것과 같은 고정 커밋을 씁니다. 경로와 커밋은 S0에서 찾아 보고하고, 사람이 확인한 뒤에 씁니다. 연결은 `find_package(TT-Metalium)`이고, 경로는 `TT_METAL_HOME`으로 받습니다.
- **Python**: uv 환경 하나. numpy, pytest. PyTorch(CPU)는 레퍼런스 교차 검증과 bfloat16 반올림 검사(`tests/test_bf16_case.py`)용 개발 의존성입니다. threadpoolctl도 개발 의존성으로, 덤프가 BLAS를 한 스레드로 고정하고 BLAS 라이브러리를 기록하는 데 씁니다.
- **C++**: C++20을 기본으로 합니다. 고정 커밋의 tt-metal이 다른 표준을 요구하면 보고합니다.
- **언어**: 코드, 주석, 커밋 메시지, README는 영어입니다. 보고서는 한국어입니다.

## 3. 저장소 구조

```text
basic-kernels/
├── CONTEXT.md                # this file (rules change only with the owner's approval)
├── README.md                 # description, build, device commands, analysis scripts, adding an op variant, CPU-only checks, layout
├── THIRD_PARTY_NOTICES.md    # MIT and Apache-2.0 notices for copied code, MNIST source (not redistributed)
├── CMakeLists.txt            # options: BK_CUDA, BK_VULKAN, BK_TT (all OFF by default)
├── CMakePresets.json         # presets: ref-only, cuda, vulkan, tt, all
├── pyproject.toml            # uv env for ref/ and tests/
├── .gitignore  .clang-format  .editorconfig
├── .github/workflows/ref.yml # CPU-only: S1-S3 checks
├── cmake/                    # glslc rule, TT-Metalium lookup
├── third_party/cnpy/         # .npy read/write for C++ (vendored, MIT)
├── dataset/                  # MNIST .gz fetched by scripts/fetch_mnist.sh, gitignored
├── ref/
│   ├── dlfs/                 # copied from the book repo common/, provenance header
│   ├── dlfs_upstream.diff    # differences of dlfs/ from the book's files, checked by scripts/check_upstream.py
│   ├── model.py              # SimpleConvNet + ChannelBatchNorm after Conv1
│   ├── gradcheck.py          # numerical vs analytic backward, float64
│   ├── crosscheck_torch.py   # independent oracle, float64
│   ├── provisional.py        # limits of the reference-side checks (provisional)
│   ├── case_spec.py          # op -> list of cases (shapes, params), batch as argument
│   ├── dump.py               # fixed seed -> cases/
│   ├── dump_check.py         # python -m ref.dump --check
│   ├── fp32_bounds.py        # float32 error bounds of the fp32 expected outputs (--check)
│   └── bf16_case.py          # rounding to bfloat16, derived cases of bk_tt variants with Float16_b inputs
├── cases/                    # generated, gitignored
├── out/                      # runner outputs and the scripts' (profile_cuda/, profile_tt/, timer_check/), gitignored
├── common/include/bk/        # tensor.h, npy_io.h, case.h, timer.h, cli.h, registry.h, ops.def, driver.h, status.h, error.h, div_up.h, guard.h, power_state.h
├── backends/
│   ├── cuda/   {kernels/, host/, gemm/, checks/, op.h, op.cu, device.*, runner.cu}  # -> bk_cuda
│   ├── vulkan/ {vk/, shaders/, host/, checks/, op.h, run_buffers.*, busy.*, runner.cpp}  # -> bk_vk
│   └── tt/     {kernels/dataflow/, kernels/compute/, host/, checks/, checks/device/, op.*, layout.*, buffer.*, device.*, iterations.*, run_files.*, launch.h, launcher.cpp, kernel_dir.cpp, runner.cpp}  # -> bk_tt (launcher), libbk_tt_runner.so
├── bench/                    # human-owned microbenchmarks: cuda/, vulkan/, tt/
├── docs/                     # harness-limits.md (what the harness does not catch), backlog.md (known work not done)
├── tests/                    # conftest.py, runner_options.py, tolerances.py, compare.py, case_files.py, fake_runner.py, fp32_candidates*, tt_bf16_candidates_tolerances.md, tt_float32_path.py, test_*.py
├── notes/                    # human-owned per-op logs
└── scripts/                  # device_check.py, with_device.py, timer_check.py, timing_table.py, sass_dump.sh, profile_cuda.sh, tt_disasm.sh, profile_tt.py, fetch_mnist.sh, check_upstream.py, check_public.sh
```

- **이름 규칙**: 바이너리는 `bk_cuda`, `bk_vk`, `bk_tt`, CMake 옵션은 `BK_*`, C++ 네임스페이스는 `bk`입니다. `ref/dlfs/`는 책 코드의 복사본이라 이름을 그대로 둡니다.
- **파일 이름**: `op번호_이름_변형`입니다(예: `op05_col2im_atomic`). 변형마다 자기 파일을 둡니다(CUDA는 커널 파일과 호스트 설정 파일, Vulkan은 셰이더와 호스트 설정 파일, TT는 compute 커널·dataflow 커널·호스트 설정 파일). 그 파일들의 이름은 이 이름으로 시작하고, 세 백엔드·테스트·노트가 같은 이름을 씁니다.
- **소유**: `kernels/`, `shaders/`, `host/`, `bench/`, `notes/` 안의 op별 파일은 사람이 씁니다. 에이전트는 디렉터리, 빌드 규칙, 등록 장치, `op00_saxpy`, 그리고 `backends/*/checks/`의 검사용 셰이더·커널과 변형(일부러 틀린 것 포함)만 만듭니다. 검사용 변형은 `bk_cuda`·`bk_vk`·`bk_tt`에 등록하지 않고 검사용 바이너리(TT는 러너 라이브러리의 검사용 사본과 그 시작 프로그램)에만 넣으며, 사람의 디렉터리와 분리해 둡니다.
- **host/ 파일의 크기**: 사람이 쓰는 op별 호스트 설정 파일이 짧게 끝나도록 골격을 설계합니다. `op00_saxpy`의 호스트 파일이 그 본보기입니다.

## 4. 레퍼런스 (`ref/`)

**출처**

- 저장소: https://github.com/WegraLee/deep-learning-from-scratch
- 커밋: `4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec` (MIT, Copyright (c) 2016 Koki Saitoh)
- 복사 대상: `common/`의 `layers.py`, `functions.py`, `optimizer.py`, `util.py`, `gradient.py` → `ref/dlfs/`
- 복사한 파일 머리에 저장소 URL, 커밋, 수정 목록을 적고, MIT 고지는 `THIRD_PARTY_NOTICES.md`에 둡니다.
- MNIST는 책 저장소 `dataset/`의 .gz 네 개를 쓰되 커밋하지 않습니다(재배포하지 않음). `scripts/fetch_mnist.sh`가 위 커밋에서 `dataset/`으로 받아 SHA-256을 확인합니다. `THIRD_PARTY_NOTICES.md`의 MNIST 항목에는 재배포하지 않는다는 것과 출처 URL을 적습니다. 책의 로더는 파일이 있으면 내려받기를 건너뛰고 같은 폴더에 `mnist.pkl` 캐시를 씁니다. `dataset/`의 .gz와 캐시는 gitignore에 넣습니다.

**책 코드에서 보존할 의미** (바꾸지 말고 그대로 재현합니다)

- **float64 계산**: 가중치가 `np.random.randn`으로 만들어져 float64이므로 계산이 float64로 올라갑니다. 정답 기준은 float64입니다.
- **Adam**: 편향 보정을 학습률에 접어 넣은 형태입니다.
  ```python
  lr_t = lr * sqrt(1 - beta2**t) / (1 - beta1**t)   # host-side scalar per step
  m += (1 - beta1) * (g - m)
  v += (1 - beta2) * (g * g - v)
  p -= lr_t * m / (sqrt(v) + 1e-7)
  ```
- **Softmax + CE**: softmax는 행 최댓값을 뺀 뒤 계산합니다. CE는 `log(y + 1e-7)`를 씁니다. 역전파는 `(y - t) / batch_size`이고 `+1e-7`을 반영하지 않습니다. 그래서 수치 미분 검사에서 이 op만 오차 바닥이 남습니다. 버그가 아니라 예외로 기록합니다.
- **im2col**: col의 한 행은 출력 위치 하나입니다. 열 순서는 채널 → 필터 행 → 필터 열입니다. conv 출력은 GEMM 뒤에 NHWC → NCHW로 전치합니다.
- **col2im**: 필터 오프셋 루프를 고정된 순서로 돌며 `+=`로 누적하므로 결과가 결정적입니다.
- **Pooling 역전파**: 순전파에서 기록한 argmax 위치로 기울기를 보내고 col2im으로 되돌립니다.
- **수치 미분**: `numerical_gradient`는 중앙 차분, h=1e-4이고 입력 배열을 제자리에서 바꿉니다.

**의도한 변경**

1. **`ChannelBatchNorm` 추가**: 채널별 BN입니다. NCHW 입력의 채널마다 N·H·W 원소에 대해 평균과 분산을 구합니다.
   - ε, 편향 분산, momentum 규약은 책의 `BatchNormalization`과 같게 둡니다(ε=`10e-7`=1e-6, momentum 0.9).
   - 책의 `BatchNormalization`은 4차원 입력을 (N, C·H·W)로 펼쳐 원소별로 정규화합니다. 지우지 않고 그대로 둡니다.
2. **`ref/model.py`**: 1권 7장 SimpleConvNet에 BN을 끼웁니다.
   - Conv1(필터 30, 5×5, pad 0, stride 1) → ChannelBatchNorm → ReLU → Pool(2×2, stride 2) → Affine(4320→100) → ReLU → Affine(100→10) → SoftmaxWithLoss
   - 입력은 (B, 1, 28, 28), 가중치 초기화는 책과 같이 std 0.01입니다.

## 5. op와 변형

| op 이름 | 내용 | 백엔드 | 커널 작성 |
| --- | --- | --- | --- |
| `op00_saxpy` | y = a·x + y. 하네스 점검용 | 전부 | 에이전트 |
| `op01_relu_fwd`, `op01_relu_bwd` | ReLU | 전부 | 사람 |
| `op01_adam` | Adam 갱신(퓨전). 입력 p·g·m·v, 파라미터 lr_t·beta1·beta2·one_minus_beta1·one_minus_beta2. 커널은 스칼라 세 개 lr_t·one_minus_beta1·one_minus_beta2를 주어진 그대로 사용(beta1·beta2에서 다시 계산하지 않음, §6) | 전부 | 사람 |
| `op02_softmax_ce` | 순전파 손실 + 역전파 dx | 전부 | 사람 |
| `op03_bn_fwd`, `op03_bn_bwd` | 채널별 BN(학습 모드). fwd는 x·gamma·beta → out·mean·var(편향 분산, ε 전), bwd는 x·gamma·dout·mean·var → dx·dgamma·dbeta | 전부 | 사람 |
| `op03_bias_grad` | bias 기울기(배치 방향 합) | 전부 | 사람 |
| `op04_gemm_tn` | dW = Xᵀ·dY(c = aᵀ·b) | 전부 | 사람 |
| `op04_gemm_nt` | dX = dY·Wᵀ(c = a·bᵀ) | 전부 | 사람 |
| `op05_im2col` | im2col | 전부 | 사람 |
| `op05_col2im` | col2im | CUDA·Vulkan | 사람 |
| `int_gemm_nn`, `int_maxpool_fwd`, `int_maxpool_bwd`, `int_bias_add` | 통합 학습에만 필요 | 전부 | 미정(스텁만) |

**변형**은 사람이 커널을 쓰면서 정합니다(예: `op05_col2im`의 `atomic`, `gather`). 레지스트리는 (op, variant) 문자열 쌍으로 함수를 찾습니다. 각 백엔드가 지원하는 모든 op에 기본 변형 두 개(`passthrough`, `zeros`)를 두고, TT에는 `passthrough_bf16`을 더해 셋을 둡니다.

- **`passthrough`**: 기대 출력(float32)을 기기에 올렸다가 그대로 내려받습니다. 커널 없이 만듭니다(CUDA `cudaMemcpy`, Vulkan 버퍼 복사, TT 버퍼 쓰기·읽기). 결과는 비트 단위로 같아야 합니다. TT는 Float32 타일 형식으로 왕복시켜 tilize/untilize 경로를 함께 검증하고, `passthrough_bf16`으로 BF16 변환 오차를 참고용으로 보고합니다. `passthrough_bf16`은 모든 float32 텐서를 기기에서 Float16_b로 두고 파생 케이스(§6)에서 돌며, 출력은 하네스가 bfloat16으로 반올림한 기대 출력과 비트 단위로 같아야 하고, 원래 fp32 기대 출력에 대한 오차는 판정하지 않고 테스트 요약에 적습니다.
- **`zeros`**: 0을 내보냅니다. 반드시 불합격이 나와야 합니다.

**`op00_saxpy`의 역할**

`passthrough`는 커널 실행과 타이머 경로를 지나가지 않습니다. `op00_saxpy`가 레지스트리 → 호스트 설정 → 커널 실행 → 기기 타이머 → 출력까지의 전체 경로를 검증하고, 사람이 op를 추가할 때 베끼는 본보기가 됩니다.

- 단순하고 읽기 쉽게 씁니다. 최적화하지 않습니다.
- TT 판은 고정 커밋의 in-tree 프로그래밍 예제(eltwise 계열)를 바탕으로 하고, 출처 경로를 파일 머리에 적습니다. 텐서 형식은 BF16이고, 계산은 기기 레지스터 정밀도에서 하고 pack에서 한 번 반올림합니다.

## 6. 케이스 (`ref/case_spec.py`, `ref/dump.py`)

- 케이스는 모델 모양에서 뽑습니다. 배치 B는 인자입니다.
  - saxpy: 길이 N인 x, y와 스칼라 a. 타이머 점검용으로 크기 두 가지(N, 4N)
  - ReLU: (B,30,24,24), (B,100)
  - BN: (B,30,24,24). 입력 분포에 따라 온순(`benign_b<B>`)과 스트레스(`stress_b<B>`) 두 케이스
  - `op03_bias_grad`: dout(B·576×30), dout(B×100), dout(B×10)을 축 0으로 더한 열별 합 db (30), (100), (10)
  - softmax+CE: 로짓 (B,10), 레이블은 정수 (B,)
  - `op04_gemm_tn`: a=X(B×4320), b=dY(B×100) → c=Xᵀ·dY(4320×100); a=col(B·576×25), b=dout(B·576×30) → c=colᵀ·dout(25×30)
  - `op04_gemm_nt`: a=dY(B×100), b=W2(4320×100) → c=dY·W2ᵀ(B×4320); a=dY(B×10), b=W3(100×10) → c=dY·W3ᵀ(B×100)
  - im2col: x (B,1,28,28), 필터 5×5
  - col2im: dcol(B·576×25) → dx (B,1,28,28), 필터 5×5; Pool1 역전파 모양 dcol(B·144×120) → dx (B,30,24,24), 필터 2×2, stride 2
  - Adam: 모델의 모든 파라미터 모양
  - `int_gemm_nn`: a=col(B·576×25), b=col_W(25×30) → c=col·col_W(B·576×30)(conv 순전파 곱); a=X(B×4320), b=W2(4320×100) → c=X·W2(B×100); a=X(B×100), b=W3(100×10) → c=X·W3(B×10)
  - `int_bias_add`: (B·576×30), (B×100), (B×10)에 bias 더하기
  - `int_maxpool_fwd`, `int_maxpool_bwd`: x (B,30,24,24), 창 2×2, stride 2. 최댓값이 동점인 창 포함
- 성능 측정용 큰 케이스는 사람이 나중에 spec에 추가합니다. 추가하기 쉬운 구조로만 만들어 둡니다. 그 전까지 `scripts/timer_check.py`는 두 백엔드의 시간을 `op00_saxpy`의 `n4x`(4N = 2²²원소, 덤프에서 가장 큰 텐서)에서만 비교합니다(`LARGE_CASE`, §9).
- 경로는 `cases/<op>/<case>/`이고, `manifest.json` 형식은 아래와 같습니다.
  ```json
  {
    "op": "op02_softmax_ce", "case": "model_b128", "seed": 0,
    "ref_commit": "<git hash of this repo>",
    "layout": "NCHW",
    "inputs":   {"x": {"file": "x.npy", "dtype": "float32", "shape": [128, 10]}},
    "expected": {"dx": {"fp64": "dx.f64.npy", "fp32": "dx.f32.npy", "shape": [128, 10]}},
    "params":   {}
  }
  ```
- **manifest 키**는 위 8개(`op`, `case`, `seed`, `ref_commit`, `layout`, `inputs`, `expected`, `params`)뿐입니다. `python -m ref.dump --check`(`ref/dump_check.py`)는 그 밖의 키를 위반으로 보고하고, 러너 쪽 manifest 파서도 그 밖의 키를 오류로 거부해야 합니다. 덤프 환경(Python·numpy 버전, BLAS 종류·버전 등)은 케이스마다 적지 않고 `cases/` 맨 위의 `environment.json` 한 파일에 적습니다.
- **텐서 이름**은 op마다 고정이고 그 op의 모든 케이스에서 같습니다. GEMM op(`op04_gemm_tn`, `op04_gemm_nt`, `int_gemm_nn`)만 일반 이름 a, b, c를 씁니다. 나머지 op는 레퍼런스 호출에서 책 코드가 쓰는 이름(x, out, dout, dx, gamma, dcol 등)을 쓰되, BN의 배치 통계는 mean·var, Adam은 p·g·m·v, saxpy는 x·y입니다. 이름 규칙과 케이스 이름 규칙은 `ref/case_spec.py` docstring에, op별 이름은 그 파일의 케이스 정의와 `python -m ref.dump --check` 출력의 표 2(Inputs and outputs per op)에 있습니다.
- **제자리 텐서**: `inputs`와 `expected`에 같은 이름이 있으면 커널은 그 버퍼를 읽고 같은 버퍼에 덮어씁니다(saxpy y, Adam p·m·v).
- **입력**은 float32로 저장합니다. 레퍼런스는 그 값을 float64로 올려서 계산합니다. `bk_tt` 변형이 입력을 Float16_b(bfloat16)로 등록하면(`bk_tt describe`), 하네스는 `ref/bf16_case.py`에서 그 입력만 bfloat16으로 한 번 반올림하고(가장 가까운 값, 동률은 짝수) 그 입력으로 기대 출력 두 벌을 레퍼런스로 다시 계산한 파생 케이스를 pytest 출력 디렉터리의 `bf16_cases/` 아래에 만들어, 그 변형을 거기서 돌리고 판정합니다(`passthrough_bf16`은 다시 계산하지 않고 Float16_b 출력의 fp32 기대 출력을 반올림합니다). manifest, 덤프, `cases/`는 바뀌지 않습니다.
- **기대 출력**은 두 벌입니다. `fp64`는 float64 레퍼런스 결과, `fp32`는 같은 레퍼런스를 float32로 돌린 결과입니다. 두 벌을 두면 정밀도 오차와 알고리즘 오차를 구분할 수 있습니다.
- **결정성**: 같은 시드로 다시 덤프하면 모든 파일의 해시가 같아야 합니다.
- **op별 계약**: manifest에 드러나지 않지만 커널이 지켜야 할 것의 주요 항목입니다. 전체 목록(im2col/col2im의 행·열 순서, params에 없는 책 수식의 상수 등)은 `ref/dump.py` 모듈 docstring의 "Contract notes"에, 자세한 내용은 `ref/case_spec.py`에 있습니다.
  - 4차원 텐서는 NCHW, 2차원 텐서는 책의 `np.dot`이 보는 행 우선 행렬이고, Pool1 모양 col2im의 dcol(B·144×120)은 행이 (n, h, w) 순서의 창, 열이 (채널, 창 행, 창 열) 순서입니다. (B·576×30) 텐서는 NCHW 텐서를 NHWC로 바꿔 행으로 펼친 것으로 행 (n·24 + h)·24 + w가 NCHW의 [n, :, h, w], 열이 채널인데, 케이스에서는 이 텐서가 4차원 텐서와 이어지지 않아(입력을 행렬로 바로 뽑음) 이 순서를 검사하지 못하므로 통합 학습을 위한 계약입니다.
  - `op01_relu_bwd`는 책의 마스크(x <= 0)대로 x = 0인 위치의 기울기도 0으로 둡니다.
  - BN(`op03_bn_fwd`, `op03_bn_bwd`)의 온순·스트레스 케이스는 둘 다 fp64 기대 출력으로 판정합니다.
  - BN 케이스의 x는 사람이 결정한 대로 정확한 격자 위에 두어서, 채널의 float32 합이 어떤 순서로 더해도 정확합니다. 그 대가로 올바른 Welford 방식 커널이 불합격할 수 있고, `op03_bn_bwd`가 주어진 통계 대신 x에서 통계를 다시 계산해도 가려낼 수 없으며, 스트레스 케이스는 B ≤ 148까지만 만들 수 있습니다.
  - `op03_bn_fwd`는 out과 채널별 mean, var를 내보냅니다. var는 편향 분산이고 ε을 더하기 전 값입니다.
  - `op03_bn_bwd`는 x, gamma, dout, mean, var를 받고, 주어진 mean·var를 통계로 쓰며 x에서 다시 계산하지 않습니다(std = sqrt(var + 1e-6)).
  - GEMM: `op04_gemm_tn`은 c = aᵀ·b, `op04_gemm_nt`는 c = a·bᵀ, `int_gemm_nn`은 c = a·b입니다. a, b는 모델이 저장한 모양 그대로이고, 전치해서 쓰는 피연산자도 전치해 저장하지 않습니다.
  - `int_maxpool_bwd`는 책과 같이 창마다 dout 값 하나를 그 창의 첫 최댓값 위치(창 안의 행 우선 순서, `np.argmax`)에만 보내고, 창의 다른 위치는 0입니다. 최댓값이 동점인 창에서도 같습니다.
  - Adam의 `params`는 `lr_t`, `beta1`, `beta2`, `one_minus_beta1`, `one_minus_beta2`입니다. 커널은 `lr_t`, `one_minus_beta1`, `one_minus_beta2`를 float32로 주어진 그대로 쓰고, `beta1`·`beta2`에서 다시 계산하지 않습니다.

## 7. 러너 규약

```bash
bk_<backend> run <op> --variant <v> --case <case_dir> --out <out_dir> [--warmup 10 --iters 100]
                 [--measure] [--spec <id>=<value> ...] [--selftest skip-op|drop-barrier]
bk_<backend> list    # prints registered (op, variant) pairs
bk_<backend> info    # device facts
bk_tt describe [<op> --variant <v>]    # what each registration says about its device tensors
```

`<backend>`는 `cuda`, `vk`, `tt`입니다. `--spec`(반복 가능)과 `--selftest drop-barrier`는 `bk_vk`만 받습니다(아래 Vulkan 절). `--measure`(측정 모드, 아래 시간 측정)는 `bk_cuda`·`bk_vk`만 받습니다. `--selftest`는 하네스 점검용이고, `skip-op`은 op 본문을 빼고 반복만 돌립니다. `describe`는 `bk_tt`만의 명령(다른 러너에서는 모르는 명령, 종료 코드 1)으로, 기기를 열지 않고 변형마다 기기 텐서에 대해 정해진 것(kind, math fidelity, 모든 텐서의 형식(형식을 등록하지 않은 int32 텐서는 Int32), 보기, 등록한 패딩 값)을 `<op> <variant> <key>: <value>` 줄로 출력하고(`<op> --variant <v>`를 주면 그 변형만 `<key>: <value>` 줄로), 하네스는 여기서 텐서의 형식을 읽습니다.

- **`list`**: 등록된 (op, variant)마다 `op variant kind precision determinism` 한 줄을 정렬해 출력합니다. kind는 `stub`, `passthrough`, `passthrough_bf16`, `zeros`, `kernel` 중 하나이고, determinism은 `det` 또는 `nondet`입니다. precision과 determinism은 허용 오차 표의 키입니다(§8). 다만 `bk_tt`의 precision은 표시용으로, 변형의 텐서 중 하나라도 Float16_b면 `bf16`, 아니면 `fp32`이고, 출력마다 그 출력의 등록 형식(`describe`)이 키의 precision을 정합니다(Float32 → `fp32`, Float16_b → `bf16`). precision이 형식과 모순되면 `bk_tt`가 거부하고(종료 코드 1, 아래) 하네스도 그 변형의 테스트를 실행 전에 실패시킵니다.
- **출력**: 기대 출력 이름마다 `<name>.npy`(float32, manifest의 shape. 4차원은 NCHW, 2차원은 행 우선 행렬, §6)와 `timing.json`을 씁니다. `nondet`으로 등록된 커널 변형의 실행은 출력마다 `<name>.min.npy`·`<name>.max.npy`(모든 반복에 걸친 원소별 최솟값·최댓값)도 씁니다(op 본문을 빼는 `--selftest skip-op`은 제외). 출력을 쓰는 실행은 시작할 때 이 실행이 쓸 출력 파일과, 쓰지 않더라도 같은 이름의 `<name>.min.npy`·`<name>.max.npy`를 먼저 지우고, `timing.json`은 모든 출력을 쓴 뒤 마지막에 씁니다. 러너는 출력 디렉터리에 이 파일들 말고는 쓰지 않습니다. 다만 `bk_tt`는 잘 끝난 실행에서 TT 런타임이 그 실행에 쓴 파일(디바이스 프로파일러의 기록과 로그)을 `tt_profiler/` 디렉터리로 옮겨 둡니다.
  ```json
  {"backend": "cuda", "op": "...", "variant": "...", "case": "...",
   "timer": "cudaEvent", "warmup": 10, "iters_ms": [0.0, 0.0, 0.0], "median_ms": 0.0,
   "host_wall_ms": 0.0}
  ```
  기기 타이머로 잰 실행의 `iters_ms`에는 시간을 잰 반복마다 기기 시간이 하나씩, `--iters`개 들어갑니다. 기기 타이머로 잰 `bk_cuda`·`bk_vk` 실행은 `host_wall_ms` 뒤에 `measure`(측정 모드를 켰는지), `power_state`(첫 시간 잰 반복 앞과 시간 잰 반복마다 뒤에 NVML로 읽은 카드의 pstate와 메모리·코어 클록, 측정 모드가 한 일), `comparable`(그 표본이 모두 실행 시작 뒤의 상태를 보일 만큼 늦게 읽혔고 메모리 클록이 카드 최대의 0.97(임시 값) 이상인지)을 더합니다(`common/include/bk/power_state.h`). 측정 모드의 실행은 `power_state`에 첫 시간 잰 반복 앞과 마지막 시간 잰 반복 뒤의 카드 프로세스 목록(`processes_before`·`processes_after`, 프로세스마다 이름·종류·메모리이고 러너 자신은 빼며 pid는 적지 않음)도 적고, 어느 목록에든 그래픽 전용 `Xorg`·`gnome-shell`(`kBaselineProcesses`) 밖의 프로세스가 있거나 목록을 읽지 못하면 그 내용을 `processes_reason`에 적고 `comparable`을 false로 둡니다. 측정 모드가 아닌 실행에서는 `processes_before`·`processes_after`·`processes_reason`이 `null`이고 `comparable`은 앞의 표본·클록 조건만으로 정해집니다. `comparable`은 시간에 붙는 표시로 코어 클록은 보증하지 않으며, 출력의 판정은 이것과 무관합니다. 시간을 재지 않는 실행과 `bk_tt`의 `timing.json`에는 `measure`·`power_state`·`comparable` 세 키가 없습니다. `bk_vk`는 마지막 키로 `spec`을 더합니다. 실행이 만든 파이프라인의 셰이더마다 specialization constant의 id와 값이고(`{"<shader>": {"<id>": <value>}}`), 파이프라인을 만들지 않은 실행은 `{}`입니다. 다른 러너의 `timing.json`에는 `spec`이 없습니다.
- **종료 코드**: 0 성공, 2 not implemented, 1 오류(사용법 오류 포함). not implemented는 stderr의 마지막 줄로 `BK_NOT_IMPLEMENTED op=<op> variant=<v>`를 쓰고, `timing.json`은 쓰지 않습니다. 사용법 오류(꼴이 틀린 옵션 값, 그 러너가 받지 않는 옵션 포함)는 변형의 kind와 상관없이 1이고, 사용법이 맞는 명령으로 `stub`을 실행하면 2입니다. 다음도 1입니다: 보호 구간이 바뀜, 결정적(`det`) 커널 변형의 출력이 첫 반복과 다름, 제자리가 아닌 입력이 바뀜(반복 경로의 실행 끝에 한 번, 올린 값과 바이트 단위로 비교하며 `bk_tt`는 입력 타일의 패딩까지 비교), `bk_vk`에서 기다리지 않은 제출, 제출하지 않은 커맨드 버퍼, 호스트 파일의 `run` 한 번에 커맨드 버퍼 65개 이상, `BK_VK_VALIDATION=1`에서 나온 validation 메시지, 기기를 여는 명령에서 잘못된 `BK_VK_VALIDATION` 값, 구조가 깨져 드라이버에 넘기기 전에 거부한 SPIR-V 모듈. `bk_tt`에서는 다음도 1입니다: Float16_b 텐서에 bfloat16으로 정확히 나타낼 수 없는 값(기기를 열기 전), 형식과 모순되는 등록의 precision(형식만으로 정해지면 시작할 때 모든 명령에서, 케이스의 텐서가 있어야 정해지면 그 케이스를 읽은 뒤 기기를 열기 전), 등록한 math fidelity와 다른 compute 커널(첫 실행 전), 시간 잰 커널 실행에서 프로그램 수 × 실행 수(`--warmup` + `--iters`)가 1000(임시 값)을 넘음(첫 실행 전), 커널 실행에 `TT_METAL_DPRINT*`·`TT_METAL_WATCHER*` 변수가 있음(기기를 열기 전). 시작 프로그램은 TT 라이브러리를 불러오기 전에 다음도 1로 거부합니다: 카드 설정을 프로세스가 끝난 뒤까지 바꾸는 변수(`TT_METAL_TDP_LIMIT_WATTS`)가 있음, `TT_METAL_RUNTIME_ROOT`가 configure 때의 체크아웃과 다른 디렉터리를 가리킴, 체크아웃에 `runtime/sfpi`가 없음.
- **시간 측정**은 기기 쪽 타이머로 하고, 호스트↔기기 전송과 레이아웃 변환은 뺍니다. 대조용으로 호스트 벽시계 시간(기기 완료 대기 포함)도 함께 적습니다. 반복마다의 출력 내려받기와 검사(보호 구간, 결정성, 최솟값·최댓값), 실행 끝의 입력 검사, 카드 상태 표본과 프로세스 목록 읽기, 측정 모드가 더한 일은 두 시간 모두에서 뺍니다. 측정 모드(`--measure`)는 첫 시간 잰 반복 바로 앞에, NVML 표본이 기준 메모리 클록을 보일 때까지(최대 6초, 임시 값) lead-in을 하고, lead-in 바로 뒤와 마지막 시간 잰 반복 뒤에 카드의 프로세스 목록을 NVML로 읽습니다. `bk_cuda`는 같은 op의 warm-up 실행을 더하고(시간 기준 warm-up, 더한 실행도 같은 검사를 거침), `bk_vk`는 둘째 큐에서 러너 자신의 버퍼 복사를 하며 이것을 실행 사이에도 계속합니다(`backends/vulkan/busy.h`). 측정 모드는 기본으로 꺼져 있고 pytest의 정확성 세션은 이 옵션을 주지 않으며, 꺼져 있으면 실행 앞·사이에 러너 자신의 일이 없고 실행 수는 정확히 `--warmup`과 `--iters`입니다.
  - CUDA: `cudaEvent`
  - Vulkan: 타임스탬프 쿼리(`timer`는 `vk_timestamp`). `timestampPeriod`와 큐의 `timestampValidBits`를 읽어서 씁니다. 한 반복의 기기 시간은 호스트 파일의 제출마다 그 커맨드 버퍼의 처음과 끝에 쓴 타임스탬프 사이 구간을 더한 값입니다(제출 사이의 시간은 빠지고, 겹쳐 실행된 제출은 둘 다 셉니다). 호스트 벽시계 시간은 반복마다 호스트 파일의 `run` 호출 전체를 잽니다. 반복 전에 시간 밖에서 준비 실행을 한 번 합니다(아래 래퍼).
  - TT: 디바이스 프로파일러(`timer`는 `tt_device_profiler`). 고정 커밋에서 켜는 방법과 출력 형식은 소스에서 확인합니다. 지금 빌드로 쓸 수 없으면 재빌드하지 말고 보고합니다. 한 반복의 기기 시간은 op 본문의 프로그램마다 프로파일러가 기록한 `DEVICE KERNEL DURATION [ns]`(그 프로그램의 모든 코어에서 첫 커널 시작부터 마지막 커널 끝까지)를 더한 값이고, 프로그램 사이의 시간과 디스패치는 빠집니다. 호스트 벽시계 시간은 프로그램을 차례로 넣고 모두 끝나기를 기다리는 구간이고, 커널 컴파일과 프로파일러 기록 읽기는 두 시간 밖입니다. 프로파일러는 시간 잰 커널 실행에서만 켭니다.
  - 반복 측정을 하지 않는 실행(커널이 아닌 변형, 그리고 `--selftest skip-op`): `timer`는 `none`, `iters_ms`는 `[]`, `median_ms`와 `host_wall_ms`는 `null`
- **TT 레이아웃**: .npy(row-major)와 타일 레이아웃 사이의 변환은 호스트에서 합니다(`backends/tt/layout.h`). 텐서는 32×32 타일로 자른 행렬이고, 등록의 보기(`.view`)가 기본값 `LastTwo`면 마지막 두 차원을 행렬로, 앞 차원을 행렬의 개수로 보며, `Flat`이면 앞 차원을 행으로 접은 행렬 하나로 봅니다(1차원 텐서는 두 보기 모두 (⌈N/32⌉, 32) 행렬). 행렬의 행과 열을 32 배수로 채우는 패딩도 같이 처리하는데, 패딩 값은 텐서마다 등록하고(`.padding`, 기본 0, 그 텐서의 형식에서 정확한 값), 내려받을 때는 패딩을 빼고 manifest의 shape로 되돌립니다. 기기 형식은 텐서마다 Float32, Float16_b, Int32(레이블) 중 하나이고(`.format`, `.formats`), `bk_tt`는 반올림하지 않으므로 Float16_b 텐서에는 bfloat16으로 정확히 나타낼 수 있는 값만 받습니다. Float32 텐서를 compute 커널에서 다루는 레지스터 설정 셋을 측정했습니다. `ComputeConfig`에 `fp32_dest_acc_en = true`를 주고 Float32 입력의 CB를 `unpack_to_dest_mode`의 `UnpackToDestFp32`로 두면 `copy_tile`·`pack_tile`은 모든 비트를 그대로 두고, SFPU의 `add_binary_tile`·`mul_binary_tile`·`mul_unary_tile`은 피연산자와 결과가 정규수인 원소에서 IEEE binary32(가장 가까운 값, 동률은 짝수)와 비트 단위로 같습니다. `fp32_dest_acc_en`만 주면 피연산자의 유효 숫자가 10비트(TF32)로 잘리고, 기본값이면 피연산자가 7비트(bfloat16)로 잘리고 결과도 bfloat16이 됩니다(이 둘은 피연산자와 결과의 편향 지수가 32~223인 원소에서 고정, `SOURCE_REGISTER_EXPONENTS`). FPU 연산(`add_tiles`, `matmul_tiles` 등)은 측정하지 않았습니다(`backends/tt/op.h`: 많아야 TF32를 담는 소스 레지스터에서 피연산자를 읽음). 관찰한 조건(펌웨어 번들 19.11.0, KMD 2.9.0), 남는 차이(subnormal, 0인 곱의 부호, NaN)와 호스트 파일의 줄은 `backends/tt/op.h`의 "A Float32 tensor computed in float32"에 있고 `tests/test_tt_device.py`가 고정합니다.

### Vulkan 호스트 래퍼 (`backends/vulkan/vk/`)

- **바탕 코드**: https://github.com/Pseudo-Lab/Cross-Platform-AI
  - 커밋 `410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051`, MIT, Copyright (c) 2026 가짜연구소 (Pseudo Lab)
  - `examples/13-multiple-dispatches/main.cpp`가 출발점입니다. `vulkan_raii.hpp`, Vulkan 1.3, C++20을 쓰고, 한 파일에 `ComputeApplication` 클래스 하나로 되어 있습니다. 다만 이 `main.cpp`는 12장(스테이징 버퍼)이 끝난 상태이고 여러 디스패치 코드는 같은 장 `README.md`의 코드 블록에만 있어서, 두 곳 모두를 출처로 씁니다(README는 따로 라이선스가 없어 저장소의 MIT로 봅니다). 11장(디스패치 동기화)과 12장(스테이징 버퍼)의 README도 읽습니다.
  - 이 코드를 여러 op가 쓸 수 있는 작은 래퍼로 다시 나눕니다. 파일 머리에 출처와 수정 내용을 적고, 고지는 `THIRD_PARTY_NOTICES.md`에 둡니다.
  - 그 저장소의 셰이더 빌드 규칙은 `find_package(Vulkan 1.3 COMPONENTS glslc)`이고 CMake 3.24 이상을 요구합니다. `--target-env=vulkan1.3 --target-spv=spv1.3`(SPIR-V 1.3)으로 컴파일하고, 이 저장소의 규칙(`cmake/BkShaders.cmake`)도 같은 플래그를 씁니다.
- **래퍼가 제공할 것**
  - 기기 선택: NVIDIA 3090을 벤더 ID로 고릅니다(소프트웨어 구현이 잡히지 않게). compute 큐 하나(op가 쓰는 큐). 그 패밀리에 큐가 둘 이상이면 둘째 큐도 만들어 측정 모드의 busy 일(`backends/vulkan/busy.h`)에만 씁니다.
  - device-local 버퍼와 staging 버퍼, 올리기·내려받기. op가 닿는 버퍼(입력, 출력, scratch 버퍼)마다 앞뒤에 4096원소 보호 구간을 둡니다. 디스크립터는 텐서의 첫 원소부터 뒤 보호 구간 끝까지를 묶으므로, 셰이더에서 런타임 배열의 `length()`는 원소 수 + 4096입니다.
  - SPIR-V로 compute 파이프라인 생성, 디스크립터 묶기, push constant
  - `dispatch`, 배리어, 커맨드 버퍼 제출·대기를 **op별 호스트 파일이 직접 순서대로 부를 수 있는** 낮은 수준의 함수로 노출합니다. 디스패치 분할과 배리어 위치를 래퍼가 대신 정하면 안 됩니다. 호스트 파일의 `run`은 돌아오기 전에 시작한 커맨드 버퍼를 모두 제출하고 모든 제출을 기다려야 하며, `run` 한 번의 커맨드 버퍼(제출)는 64개까지입니다. 파이프라인, 디스크립터 세트, scratch 버퍼는 반복 전에 시간 밖에서 `run`을 한 번 부르는 준비 실행에서만 만듭니다. 이 규칙을 어기면 종료 코드 1입니다.
- **바탕 코드에 없어서 덧붙일 것**
  - 타임스탬프 쿼리
  - specialization constant: 러너 인자 `--spec <id>=<value>`를 파이프라인 생성에 전달. 값은 그 id를 선언한 모든 파이프라인에 적용하고, 형은 SPIR-V 모듈의 선언을 따릅니다. 어느 파이프라인도 선언하지 않은 id, 선언된 형에 맞지 않는 값, 파이프라인을 만들지 않는 실행(`passthrough`, `zeros`, `--selftest skip-op`)에 준 `--spec`은 종료 코드 1입니다. 꼴(`<id>=<value>`, id는 10진수)과 같은 id의 중복은 명령줄에서 사용법 오류로 거릅니다. 파이프라인이 쓴 값은 `timing.json`의 `spec`에 남습니다.
  - 기능 켜기: `shaderFloat16`, 16비트 스토리지, subgroup 크기 제어(`computeFullSubgroups` 포함), 그리고 지원되면 `VK_EXT_shader_atomic_float`와 `VK_KHR_shader_clock`(`shaderDeviceClock`)
  - validation 스위치: 환경 변수 `BK_VK_VALIDATION=1`이면 `VK_LAYER_KHRONOS_validation`을 동기화 검사까지 켜고, 메시지를 stderr로 냅니다. validation·performance 유형의 warning·error 메시지가 하나라도 나오면 기기를 닫은 뒤까지 세어 종료 코드 1입니다. 값이 `0`이거나 비어 있으면 끄고, 그 밖의 값이면 기기를 여는 명령은 종료 코드 1입니다. 사람이 일부러 배리어나 바인딩을 망가뜨려 보는 점검에 씁니다. `--selftest drop-barrier`는 반복마다 출력 버퍼를 초기화하는 명령을 배리어 없이 op의 첫 커맨드 버퍼 앞부분에 기록해, 레이어가 그 위험을 잡는지 확인합니다.
- **`bk_vk info` 출력 항목**
  - 기기 이름, 벤더 ID, 드라이버 버전, API 버전
  - subgroup 크기(최소·최대)와 지원 연산
  - `shaderBufferFloat32AtomicAdd`, `shaderSharedFloat32AtomicAdd`
  - `timestampPeriod`, `timestampValidBits`
  - 워크그룹 최대 크기·호출 수, 공유 메모리 최대 크기
  - 메모리 타입 목록(heap, property flags)
  - compute 큐 패밀리와 그 플래그·큐 개수, `robustBufferAccess`, `shaderDeviceClock`, 인스턴스 버전, validation 켜짐 여부(켜면 레이어의 spec 버전과 implementation 버전도)
  - 카드의 성능 상태: NVML로 읽은 pstate, 최대 메모리 클록, 최대 코어 클록(읽을 수 없으면 그 이유)

### CUDA·TT 러너

- **CUDA**: 기기 버퍼 할당, 올리기·내려받기, `cudaEvent` 타이머, 레지스트리. op가 닿는 버퍼(입력, 출력, scratch 버퍼)마다 앞뒤에 4096원소 보호 구간을 두고 커널에는 텐서의 첫 원소 주소를 넘기며, 반복마다 보호 구간과 출력(결정성, 최솟값·최댓값)을 검사합니다. `backends/cuda/gemm/`에는 사람의 cuda-kernels 저장소에서 v4g2b 커널 파일을 복사해 둡니다. 저장소 위치는 S0에서 찾아 보고합니다. 복사한 파일마다 첫 줄에 출처 주석과 빈 줄을 더한 것 말고는 수정하지 않으며(그 아래는 원본과 바이트 단위로 같음), `int_gemm_nn`에 연결하지 않습니다(경계 처리 미정).
- **TT**: 기기 열기·닫기, DRAM 버퍼, tilize/untilize, 패딩, 프로파일러 연결, 레지스트리. 커널 소스 경로는 빌드 디렉터리 기준 상대 경로나 CMake 정의로 넘깁니다. `bk_tt`는 TT 라이브러리를 링크하지 않는 시작 프로그램으로, TT 런타임의 환경 변수를 정한 뒤에야 러너 라이브러리 `libbk_tt_runner.so`를 불러옵니다(TT 라이브러리는 초기화하면서 그 일부를 읽습니다). 시작 프로그램은 모든 명령에서 TT 라이브러리 안의 프로파일러 클라이언트(Tracy)가 TCP 리스너(포트 8086)를 루프백에만 묶고 프로세스 표본 수집을 하지 않게 하며, 커널 캐시는 이 빌드 디렉터리에, 임시 파일·로그·프로파일러 파일은 저장소의 `out/bk_tt_runtime/` 아래에 두고, inspector를 끄고, TT 런타임이 tt-smi용 메모리 추적 세그먼트를 `/dev/shm`에 만들지 않게, TT 라이브러리가 기기를 열 때 시작하는 MPI가 TCP 리스너를 열지 않고 `/dev/shm`에 쓰지 않게, hwloc이 GPU 드라이버를 불러오지 않게 하며, `TT_METAL_RUNTIME_ROOT`가 없으면 configure 때의 `TT_METAL_HOME`으로 둡니다(전체 목록은 `backends/tt/op.h`). 이 변수들과 상관없이 카드를 여는 실행마다 사용자 모드 드라이버가 `/dev/shm`의 잠금 파일(`TT_UMD_LOCK.*`)과 `/dev/hugepages-1G`의 1 GiB hugepage 파일(카드의 호스트 메모리)을 열고 설계대로 실행 뒤에도 남기며, 하네스는 이것들을 그대로 둡니다. Tracy 클라이언트가 로컬 네트워크에 보내는 알림(255.255.255.255, 포트 8086으로 가는 UDP 브로드캐스트: TT 라이브러리를 불러오는 명령마다 시작할 때, 약 3초마다, 끝날 때)은 이 빌드에서 컴파일 시점에만 끌 수 있어 그대로 나갑니다. 버퍼는 DRAM 뱅크에 흩어진 타일 page라서 보호 구간도 page 단위로 앞뒤에 두고(p150a에서 각 8 page, 8192원소), 커널에는 첫 타일의 주소를 넘깁니다(`backends/tt/buffer.h`).

## 8. 테스트 (`tests/`)

- **파라미터화**: 빌드된 러너 × 등록된 변형 × 케이스 조합으로 만듭니다.
- **`compare.py`** 가 보고할 것
  - 최대 절대 오차, 최대 상대 오차
  - |a − e|/한도가 가장 큰 원소의 다차원 인덱스
  - 허용 오차를 넘은 원소 수
  - NaN이나 Inf가 하나라도 있으면 실패
- **`tolerances.py`**: (backend, 정밀도, 결정성) 키마다 (op, 출력)별 허용 오차 표를 `PROVISIONAL` 블록에 둡니다. 형식은 원소마다 |a − e| ≤ atol + rtol·|e|(isclose)이고, BN 출력은 fp64 기대 출력, 나머지는 fp32 기대 출력과 비교합니다. atomic처럼 덧셈 순서가 바뀌는 변형은 비결정으로 표시합니다. 지금 cuda·vk의 비결정(`nondet`) 키는 결정(`det`) 키와 같은 표(`FP32`)를 가리킵니다. 결정적 변형은 모든 반복의 출력이 첫 반복과 비트 단위로 같아야 하고(러너가 검사), 비결정 변형은 `<name>.min.npy`·`<name>.max.npy`(§7)도 같은 허용 오차로 판정해, 마지막 반복만이 아니라 모든 반복의 출력을 봅니다. 값은 `PROVISIONAL`이고, 알려진 약점을 블록에 함께 적습니다. TT 키에는 별도 표를 둡니다. TT 키는 둘이고, 하네스는 `bk_tt` 변형의 출력마다 그 출력의 등록 형식으로 키를 고릅니다(§7 `list`): Float32 출력은 `("tt", "fp32", "det")`, 곧 `FP32`와 같은 값을 가진 별도 표 `TT_FP32`(끝까지 float32로 계산한 출력용, 측정한 레지스터 설정은 §7 TT 레이아웃)로, Float16_b 출력은 `("tt", "bf16", "det")`의 표 `TT_BF16`으로 판정합니다. `TT_BF16`은 입력을 bfloat16으로 반올림하고 float32로 계산해 출력을 한 번 반올림하는 numpy 모델에 `FP32`의 규칙을 적용한 값으로, 그 모델이 math fidelity와 SFPU 근사를 빠뜨려 보정되지 않은 값입니다. 모델은 출력을 가장 가까운 값으로, 동률은 짝수로 반올림하는데, 기기의 pack은 `op00_saxpy`(float32 대상 레지스터, 펌웨어 번들 19.11.0, KMD 2.9.0)에서 가장 가까운 값으로, 동률은 0에서 먼 쪽으로 반올림하는 것이 관찰되었습니다(`tests/test_tt_device.py`가 고정). 둘은 정확한 동률에서만 다르고 둘 다 반올림 전 레퍼런스에서 bfloat16 ulp의 절반 안에 있으므로, 규칙의 값은 달라지지 않습니다. `TT_BF16`의 Adam 항목(p, m, v)도 이 모델, 곧 모든 텐서를 bfloat16으로 둔 경우의 값입니다. p, m, v를 Float32로 등록한 Adam 변형의 그 출력은 `TT_FP32`로 판정되고, 이때 `tests/fp32_candidates.py`의 must-fail Adam 계산은 시드 0~4, B = 100·128에서 g가 Float16_b든 Float32든 모두 잡힙니다(`tests/test_tt_formats.py`). TT의 비결정 키는 아직 없습니다. Float16_b 입력을 등록한 `bk_tt` 변형의 출력은 파생 케이스(§6)의 기대 출력, 곧 반올림한 입력으로 다시 계산한 레퍼런스와 비교합니다.
  - 한도를 넓히는 변경은 차이의 원인을 적은 `notes/` 항목을 가리켜야 하고, 바꾼 뒤에도 틀린 답 테스트와 후보 테스트(그럴듯한 틀린 계산)가 모두 통과해야 합니다.
  - 변형별 예외 한도(override)는 올바르지만 덜 정확한 알고리즘을 변형으로 등록할 때 그 변형에만 씁니다. 이유 문자열이 반드시 있어야 하고, 테스트 요약에 목록으로 나옵니다.
  - 테스트 요약의 절 "tt kernels: the must-fail computations their registered formats' limits do not catch"는 세션이 판정한 `bk_tt` 커널마다 그 형식과 출력별 키를 보이고, 그 등록 형식의 모델(Float16_b 입력만 반올림해 레퍼런스를 다시 계산하고, Float16_b 출력만 한 번 반올림하고, 출력마다 자기 형식의 표로 판정)에서 그 한도가 잡지 못하는 must-fail 계산(`tests/fp32_candidates.py`, 시드 0~4, B = 100·128)을 비와 놓친 인스턴스 수와 함께, 없으면 `uncaught: none`을 적습니다. 판정하지 않는 정보입니다.
- **건너뜀**: 러너나 케이스가 없으면 실패입니다. `--allow-missing-backend`를 줄 때만 skip하고, skip 개수를 요약에 보이게 합니다. 백엔드에 뜻이 없는 테스트(`bk_vk`·`bk_tt` 전용 테스트를 다른 백엔드로 돌릴 때, Vulkan이나 TT에 해당하지 않는 반복 테스트 등)와, 저장소 밖의 디렉터리가 필요한데 pytest와 시스템의 임시 디렉터리가 모두 pytest 프로젝트 안에 있을 때의 테스트는 사유를 보이며 skip합니다. 사유를 보이는 skip의 전체 목록은 §1.5에 있습니다. 기본 백엔드는 `cuda,vk,tt`이고, 러너가 없을 때의 실패 메시지는 하드웨어 없이 돌리는 명령 `uv run pytest --backends=fake`를 알려 줍니다.
- **환경이 다를 때**: 고정해 둔 측정값과 정확히 비교하는 두 테스트는 환경(numpy 버전, BLAS 등)이 측정 때 기록한 환경과 다르면, 다른 항목을 보이며 skip합니다.
- **세션과 실행**: pytest 세션은 시작할 때 케이스 디렉터리를 `ref.dump --check`와 같이 검사하고, 위반이 있으면 테스트를 돌리지 않고 멈춥니다. 러너를 처음 띄우기 바로 전에는 `scripts/device_check.py`가 요청한 하드웨어 백엔드의 기기를 읽기만 해서 한 번 확인하고(3090: 화면 계열 `Xorg`·`gnome-shell`·`rustdesk`(종류 무관, `DISPLAY_FAMILY`) 밖의 프로세스나 이름을 읽을 수 없는 프로세스, p150a: 드라이버의 칩 잠금, 이 사용자가 연 기기 노드, 드라이버의 파일이 쥔 것보다 많은 1 GiB hugepage 사용이나 예약), 사용 중이거나 확인할 수 없으면 러너를 띄우지 않고 멈춥니다(종료 코드 2). 이 점검은 그 순간의 것이라 그 뒤에 카드를 잡는 프로세스는 보지 못합니다. `scripts/with_device.py`(래퍼)는 같은 점검을 이름을 준 백엔드마다 돌려, 모두 사용 가능할 때만 명령을 시작하고 아니면 시작하지 않고 종료 코드 75로 끝납니다. 판단은 셸의 `&&`나 파이프가 아니라 래퍼가 하고, 사용법과 한계(이름을 주지 않은 백엔드는 점검하지 않음, 잠금이 없어 함께 시작한 둘이 모두 통과할 수 있음)는 README "Device commands"에 있습니다. 러너에게는 실행마다 빈 출력 디렉터리를 줍니다.
- **not implemented**(종료 코드 2)는 stderr의 마지막 줄이 `BK_NOT_IMPLEMENTED op=<op> variant=<v>`일 때만 xfail입니다. 그 줄이 없는 종료 코드 2는 실패입니다.
- **틀린 답 테스트** (`test_harness_negative.py`): 기대 출력을 아래처럼 망가뜨리면 `compare()`가 반드시 실패해야 합니다. 만들 수 없는 조합(원소가 하나인 출력의 전치와 밀기)은 해당 없음으로 목록에 적습니다. 러너가 범위 밖 읽기·쓰기와 제자리가 아닌 입력의 덮어쓰기를 잡는지는 `tests/test_runner_iterations.py`가 백엔드마다 같은 이름의 검사 변형으로 확인하고, `bk_tt`에 등록한 보기와 패딩 값이 기기의 타일에 그대로 닿는지, 등록과 다른 math fidelity의 거부, 입력 타일의 패딩에 쓴 것의 검출은 `tests/test_tt_device.py`가 확인합니다.
  - 원소 하나에 허용 오차의 10배 오차
  - 전치(출력을 정사각이 아닌 2차원으로 보고 전치. 1차원 출력도 같음)
  - 한 칸 밀기(roll 1)
  - NaN 하나
  - 전부 0
- 모든 러너에서 `zeros`는 실패, `passthrough`는 오차 0이어야 합니다.
- **CI** (`.github/workflows/ref.yml`): 하드웨어 없이 S1~S3 검증(gradcheck, PyTorch 대조, 덤프 결정성, 가짜 러너 테스트)만 돌립니다. 결정성은 같은 러너에서 두 번 덤프해 해시를 비교합니다. 200 seed 스윕과 `scripts/check_upstream.py`(고정 커밋의 책 코드와 `ref/dlfs/` 비교)는 별도 단계이고, 로컬 기본 pytest의 스윕은 2 seed입니다. CPU 코드 경로(BLAS 커널, numpy의 exp·log 대상)는 고정합니다. `scripts/check_public.sh`는 CI가 아니라 push 전 로컬 점검입니다. push는 사람이 하므로 로컬에서 같은 명령이 통과하는 것까지 확인합니다.

## 9. 단계와 통과 기준

| 단계 | 만들 것 | 통과 기준 |
| --- | --- | --- |
| S0 세팅 | 환경 조사, `git init`(브랜치 `main`), §3의 골격, 최상위 CMake·프리셋, uv 환경, `.gitignore` 등 설정 파일, README 스텁, `THIRD_PARTY_NOTICES.md` | 백엔드를 모두 끈 상태로 CMake configure 성공. `uv sync`와 `uv run pytest` 실행(S0 시점에는 테스트 0개 수집. 러너 테스트가 생긴 뒤로 옵션 없는 `uv run pytest`는 러너가 없으면 실패, §8). 환경 조사표 제출 |
| S1 레퍼런스 | `ref/dlfs/` 복사·변경, `model.py`, `gradcheck.py`, `crosscheck_torch.py`, `scripts/fetch_mnist.sh`, `scripts/check_upstream.py` | 작은 모양(B=2, C=3, H=W=6 등)에서 모든 역전파가 수치 미분과 맞음. softmax+CE는 §4의 예외로 기록. PyTorch 대조표 제출 |
| S2 케이스 | `case_spec.py`, `dump.py`(`--check` 포함), manifest, `environment.json` | B=100과 B=128 모두 덤프. 재덤프 해시 일치. `python -m ref.dump --check` 위반 없음과 그 출력의 표 두 개 제출 |
| S3 테스트 | `compare.py`, `tolerances.py`, conftest, 가짜 러너, 틀린 답 테스트, 그럴듯한 틀린 계산과 후보 테스트, `ref/provisional.py`, CI 워크플로 | `uv run pytest --backends=fake`: numpy 가짜 러너(기대 출력을 그대로 씀)로 전체를 돌렸을 때 passthrough 통과, 틀린 답 전부 실패, 후보 테스트 통과 |
| S4 CUDA | `common/`, cnpy, `bk_cuda` 골격, 레지스트리, 모든 op의 스텁·`passthrough`·`zeros`, `op00_saxpy` | `bk_cuda list` 출력. passthrough 전부 통과, zeros 전부 실패, 스텁 xfail. saxpy 통과와 타이머 점검 |
| S5 Vulkan | 래퍼, glslc 규칙, `bk_vk`(`info` 포함), `op00_saxpy` | S4와 같은 기준. `bk_vk info` 출력 제출. `BK_VK_VALIDATION=1`에서 saxpy가 validation 메시지 없이 실행 |
| S6 TT | `bk_tt` 골격(기기, DRAM 버퍼, tilize/untilize, 패딩, 프로파일러), `op00_saxpy` | S4와 같은 기준. `passthrough_bf16` 오차 보고 |
| S7 스크립트 | SASS 덤프(`scripts/sass_dump.sh`), TT TRISC ELF 역어셈블(`scripts/tt_disasm.sh`), 프로파일러 실행 래퍼(ncu `scripts/profile_cuda.sh`, TT `scripts/profile_tt.py`), `timing.json` 모음 표(`scripts/timing_table.py`) | `op00_saxpy`로 각 스크립트 시연 |

통합 학습 러너(`train`)와 손실 곡선 비교는 이번 범위가 아닙니다.

**S0 환경 조사표에 넣을 것**

- `nvidia-smi`의 드라이버·GPU, `nvcc --version`, CMake 버전, 컴파일러 버전
- `vulkaninfo --summary`: 3090의 API 버전. `glslc --version`, validation layer 유무, `vulkan_raii.hpp` 위치와 헤더 버전
- tt-vggt 포크의 위치, 그것이 쓰는 tt-metal의 경로·커밋·빌드 종류, `find_package(TT-Metalium)`이 그 빌드를 찾는지, 디바이스 프로파일러를 쓸 수 있는 빌드인지
- cuda-kernels 저장소의 위치와 v4g2b 파일 경로
- uv 버전, Python 버전
- 부족한 것과 해결 방법 후보(설치는 하지 않음)

**타이머 점검(S4~S6)**

`op00_saxpy`를 크기 N과 4N에서 돌려 아래를 보고합니다. 합격선은 두지 않고 수치만 냅니다.

- 기기 타이머 중앙값의 비율(4N / N)
- 기기 타이머 시간과 호스트 벽시계 시간의 차이
- 반복 간 편차(최소, 중앙값, 최대)

`scripts/timer_check.py <backend>`가 이 세 수치를 냅니다. 기기를 쓰는 명령이라 래퍼(§8)로 시작하고, 스크립트도 실행마다 그 앞에서 기기를 다시 점검합니다. `bk_cuda`·`bk_vk`는 측정 모드(§7)로 돌리고, 수치 앞에 실행마다 `timing.json`이 기록한 카드 상태(`comparable`, pstate와 메모리·코어 클록, 측정 모드가 한 일, 첫 시간 잰 반복 앞과 마지막 뒤의 카드 프로세스, 기록된 사유 `reason`·`processes_reason`)를 한 줄로 보이며, `comparable`이 참이 아닌 실행에서 나온 수치에는 `[not comparable]`을 붙입니다. 비교하는 두 실행(n1x와 n4x, 백엔드를 둘 주면 n4x의 두 백엔드 실행)은 메모리·코어 클록을 나란히 보이고, 코어 클록이 5 %를 넘게 다르면(두 실행의 범위에서 가장 먼 값끼리 재므로 범위가 겹쳐도) 그 쌍에서 나온 수치에 표시를 붙입니다. 백엔드를 둘(A, B) 주면 두 백엔드를 큰 케이스 `n4x`(§6)에서만 비교하고 그 쌍을 양쪽 순서로 잽니다: A n1x, A n4x, B n4x, B n1x, B n4x, A n4x의 여섯 실행을 차례로 하고, 두 순서의 비(B / A)를 평균하지 않고 둘 다 보이며, 두 비가 5 %(임시 값)를 넘게 다르면 순서 줄에 표시를 붙입니다. n1x는 백엔드 사이에서 비교하지 않습니다. 이 표시들은 종료 상태와 무관합니다. `bk_tt`는 측정 모드와 카드 상태 기록이 없고, n1x·n4x의 파생 케이스(§6)로 돕니다.

**분석 스크립트(S7)**

- `scripts/sass_dump.sh [NAME]`: `bk_cuda`의 커널마다 `cuobjdump -sass`의 SASS(`NAME`을 주면 이름에 그것이 든 커널만). 프로그램 파일만 읽고 기기를 열지 않습니다.
- `scripts/profile_cuda.sh OP VARIANT CASE_DIR`: `bk_cuda` 실행 한 번(`--warmup 0 --iters 1`, 측정 모드 없음)의 모든 커널을 Nsight Compute로 프로파일합니다. 기본은 `--clock-control none`입니다(ncu 자신의 기본 `base`는 GPU 클록을 고정함). `--clock-control base`를 줄 수 있고, 그것은 사람이 고르며 그 실행 동안 GPU의 클록 상태를 바꿉니다. `ncu --help`가 나열하는 나머지 값 `reset`("Reset GPU clocks and exit")은 프로파일하지 않으므로 받지 않습니다. 쓴 값은 출력에 적습니다. 그 실행의 `timing.json`은 ncu의 재실행 아래에서 잰 것이라 비교할 시간이 아닙니다.
- `scripts/profile_tt.py OP VARIANT CASE_DIR`: `bk_tt` 커널 변형의 시간 잰 실행 한 번(기본 warm-up 10, 시간 잰 반복 100)의 디바이스 프로파일러 기록을 프로그램별로 요약하고(칩 주파수, 프로그램마다 `DEVICE KERNEL DURATION [ns]`와 RISC별 열의 최소/중앙값/최대), 시간 잰 반복마다 프로그램 합 / 1e6이 `timing.json`의 `iters_ms` 값과 정확히 같은지 봅니다(다르면 종료 코드 1). Float16_b 입력을 등록한 변형은 파생 케이스(§6)에서 돌립니다.
- `scripts/tt_disasm.sh KERNEL`: TT compute 커널의 TRISC 셋(unpack, math, pack)의 ELF(`trisc<N>.elf.xip.elf`, 런타임이 코어에 올리는 것)를 빌드의 커널 캐시(`build/tt/tt-cache`)에서 찾아, `bk_tt`가 쓰는 TT-Metalium 루트의 SFPI `riscv-tt-elf-objdump -d`로 역어셈블합니다. 파일만 읽고 기기를 열지 않습니다. 커널은 실행이 처음 쓸 때 컴파일되므로 새 빌드에서는 먼저 `profile_tt.py`(또는 테스트)를 돌립니다.
- `scripts/timing_table.py [DIR]`: `DIR`(기본 `out/`) 아래의 `timing.json`을 파일마다 한 행으로, 기록된 그대로 탭으로 나눈 표에 모읍니다. 빼는 실행이 없고, 시간을 반올림하거나 평균하지 않으며, 두 실행을 비교하는 수치를 만들지 않습니다(백엔드 비교는 `scripts/timer_check.py`만). 파일만 읽습니다.
- 출력: `profile_cuda.sh`는 `out/profile_cuda/<op>/<variant>/<case>/`(ncu 보고서, 실행의 출력, ncu의 로그와 임시 파일), `profile_tt.py`는 `out/profile_tt/<op>/<variant>/<case>/`(실행의 출력과 프로파일러 기록, `bk_tt`가 출력한 것을 담은 `bk_tt.log`, 파생 케이스)에 두고, 두 스크립트는 자기 표시가 있는 디렉터리만 비웁니다. 두 프로파일 스크립트는 기기를 쓰는 명령이라 래퍼(§8)로 시작합니다.

**PyTorch 대조(S1) 세부**

- 모두 float64, CPU에서 합니다.
- 대상: relu, softmax+CE(손실은 `+1e-7` 차이를 감안), conv(im2col 경로) 순전파·역전파와 `F.conv2d`, maxpool과 `F.max_pool2d`
- **ChannelBatchNorm**: `F.batch_norm(training=True, eps=1e-6)`와 대조합니다. 학습 모드의 출력과 기울기만 비교하고 running 통계는 제외합니다. PyTorch는 momentum 표기가 반대(책 0.9 = PyTorch 0.1)이고 running_var에 비편향 분산을 쓰기 때문입니다.
- **Adam**: 양쪽 모두 ε=0으로 두고 `torch.optim.Adam`과 여러 스텝을 대조합니다. ε 위치가 달라도 ε=0이면 두 식이 같아집니다.

## 10. 보고 형식 (단계마다)

1. 만든 것: 파일 목록
2. 검증 방법: 실행한 명령과 결과(표 또는 로그 발췌)
3. 계획과 달라진 점과 그 이유
4. 사람이 결정해야 할 질문
