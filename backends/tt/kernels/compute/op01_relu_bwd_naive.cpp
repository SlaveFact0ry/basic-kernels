// x [n, c, h, w] or [n, d], dout [same as x], dx [same as x]
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"


void kernel_main() {
// [K1:ARGS] 인자 수신
  const uint32_t n_tiles = get_arg_val<uint32_t>(0);

  // [K2:CB] CB 식별
  constexpr auto cb_x = tt::CBIndex::c_0;
  constexpr auto cb_dout = tt::CBIndex::c_1;
  constexpr auto cb_dx = tt::CBIndex::c_16;

  constexpr uint32_t dst_reg = 2;

  // [K4:INIT] 하드웨어 · 연산 초기화
  init_sfpu(cb_x, cb_dx);


  for(uint32_t i = 0; i < n_tiles; i++){

    // [C1:WAIT]
    cb_wait_front(cb_x, 1);
    cb_wait_front(cb_dout, 1);

    // [C2:ACQUIRE] DST 레지스터 확보
    tile_regs_acquire();

    // [C3:OP] 연산 (unpack → math)
    copy_tile_init(cb_x);
    copy_tile(cb_x, 0, 0);
    copy_tile_init(cb_dout);
    copy_tile(cb_dout, 0, 1);

    gtz_tile_init();
    gtz_tile(0);

    mul_binary_tile_init();
    mul_binary_tile(0, 1, dst_reg);


    // [C4:COMMIT] DST 를 packer 에 인계 · 대기
    tile_regs_commit();
    tile_regs_wait();

    // [C5:PACK] DST → 출력 CB (reserve · pack · push)
    cb_reserve_back(cb_dx, 1);
    pack_tile(dst_reg, cb_dx);
    cb_push_back(cb_dx, 1);

    // [C6:POP] 입력 CB 타일 해제
    cb_pop_front(cb_x, 1);
    cb_pop_front(cb_dout, 1);

    // [C7:RELEASE] DST 레지스터 반납
    tile_regs_release();
  }
}
