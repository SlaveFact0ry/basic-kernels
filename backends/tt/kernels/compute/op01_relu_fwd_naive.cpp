// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// op01_relu_fwd naive, the compute kernel: out = max(x, 0).
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d:
// the frame of tt_metal/programming_examples/eltwise_binary/kernels/compute/tiles_add.cpp. Modified for
// basic-kernels: the circular buffers and arguments are this op's.
// ============================================================================
// [KERNEL:COMPUTE] 입력 CB 의 타일마다 out = max(x, 0) 을 계산해 출력 CB 로 내보낸다
//   흐름 : CB c_0 → (연산 미작성) → CB c_16
//   공통 : K1 K2
//   미작성 : K4 | C1 C2 C3 C4 C5 C6 C7 (초기화 · 타일 루프)
//   고유 : 없음
// ============================================================================
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

void kernel_main() {
  // [K1:ARGS] 인자 수신 (런타임 / compile-time) — 호스트 SetRuntimeArgs 순서: 타일 수
  const uint32_t n_tiles = get_arg_val<uint32_t>(0);

  // [K2:CB] CB 식별 (인덱스 · 타일 크기 · 객체) — 입력 c_0 / 출력 c_16
  constexpr auto cb_x = tt::CBIndex::c_0;
  constexpr auto cb_out = tt::CBIndex::c_16;

  constexpr uint32_t dst_reg = 0;


  // [K4:INIT] 하드웨어 · 연산 초기화
  init_sfpu(cb_x, cb_out);
  relu_tile_init();
  copy_tile_init(cb_x);

  for (uint32_t i = 0; i < n_tiles; i++){
    // [C1:WAIT] 입력 CB 타일 대기
    cb_wait_front(cb_x, 1);

    // [C2:ACQUIRE] DST 레지스터 확보
    tile_regs_acquire();

    // [C3:OP] 연산 (unpack → math)
    copy_tile(cb_x, 0, dst_reg);
    relu_tile(dst_reg);

    // [C4:COMMIT] DST 를 packer 에 인계 · 대기
    tile_regs_commit();
    tile_regs_wait();

    // [C5:PACK] DST → 출력 CB (reserve · pack · push)
    cb_reserve_back(cb_out, 1);
    pack_tile(dst_reg, cb_out);
    cb_push_back(cb_out, 1);

    // [C6:POP] 입력 CB 타일 해제
    cb_pop_front(cb_x, 1);

    // [C7:RELEASE] DST 레지스터 반납
    tile_regs_release();
  }

}
