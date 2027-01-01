# 분석 스크립트

[English](analysis-scripts.md) | 한국어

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
