# 기기 명령

[English](device-commands.md) | 한국어

RTX 3090이나 Tenstorrent 카드를 사용하는 모든 명령(하드웨어 러너를 쓰는 테스트 세션, 러너의 `run`이나 `info`,
`scripts/timer_check.py`, `scripts/profile_cuda.sh`, `scripts/profile_tt.py`)은 `scripts/with_device.py`를 통해 시작합니다.
기기를 열지 않는 명령은 그대로 시작합니다. `ctest --preset cuda`, `vulkan`, `tt`(러너의 `list`, `bk_tt describe`, 점검
프로그램, SPIR-V 도구, 컴파일 한 번. 이들의 어느 프로세스도 기기 파일을 열지 않습니다), [CPU 전용 점검](../README.ko.md#cpu-전용-점검),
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
비어 있고 사용 중인 핸들이나 추가 hugepage가 없을 때 비어 있는 것으로 봅니다([Tenstorrent 러너](tt-runner.ko.md)). 한계가 두 가지 있습니다.
지정하지 않은 백엔드를 여는 명령은 그 백엔드에 대해 점검을 받지 않습니다. 또 래퍼는 잠금을 잡지 않으므로, 함께 시작한 두
호출이 모두 통과할 수 있습니다(점검은 그 순간에 대한 것입니다). 테스트 세션도 첫 러너가 시작하기 직전에 한 번 점검하며,
사용할 수 없는 기기가 있으면 중단합니다(종료 코드 2). `scripts/timer_check.py`는 몇 분 간격으로 이어지는 자신의 실행마다
그 전에 다시 점검하며, 그 자체도 다른 모든 기기 명령처럼 래퍼를 통해 시작합니다.
