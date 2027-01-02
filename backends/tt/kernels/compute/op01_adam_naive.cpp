// p, g, m, v [one shape for all four]; p, m, v in place
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/copy_dest_values.h"

void kernel_main() {
  // [K1:ARGS]
  const uint32_t n_tiles = get_arg_val<uint32_t>(0);
  const uint32_t lr_t_bits = get_arg_val<uint32_t>(1);  // lr_t, the float32's bits
  const uint32_t one_minus_beta1_bits = get_arg_val<uint32_t>(2);  // one_minus_beta1, the float32's bits
  const uint32_t one_minus_beta2_bits = get_arg_val<uint32_t>(3);  // one_minus_beta2, the float32's bits

  // [K2:CB]
  constexpr auto cb_p = tt::CBIndex::c_0;
  constexpr auto cb_g = tt::CBIndex::c_1;
  constexpr auto cb_m = tt::CBIndex::c_2;
  constexpr auto cb_v = tt::CBIndex::c_3;
  constexpr auto cb_p_out = tt::CBIndex::c_16;
  constexpr auto cb_m_out = tt::CBIndex::c_17;
  constexpr auto cb_v_out = tt::CBIndex::c_18;

  // [K4:INIT] 하드웨어 · 연산 초기화
  init_sfpu(cb_p, cb_p_out);

  for(uint32_t i = 0; i < n_tiles; i++){
    // [C1:WAIT]
    cb_wait_front(cb_p, 1);
    cb_wait_front(cb_g, 1);
    cb_wait_front(cb_m, 1);
    cb_wait_front(cb_v, 1);

    // [C2:ACQUIRE]
    tile_regs_acquire();

    // [C3:OP]
    copy_tile_to_dst_init_short_with_dt(cb_p, cb_g);
    copy_tile(cb_g, 0, 1);
    copy_tile_to_dst_init_short_with_dt(cb_g, cb_m);
    copy_tile(cb_m, 0, 2);
    copy_tile_to_dst_init_short_with_dt(cb_m, cb_v);
    copy_tile(cb_v, 0, 3);

    // m
    sub_binary_tile_init();
    sub_binary_tile(1, 2, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, one_minus_beta1_bits);
    add_binary_tile_init();
    add_binary_tile(2, 0, 2);


    // v
    mul_binary_tile_init();
    mul_binary_tile(1, 1, 0);
    sub_binary_tile_init();
    sub_binary_tile(0, 3, 1);
    binop_with_scalar_tile_init();
    mul_unary_tile(1, one_minus_beta2_bits);
    add_binary_tile_init();
    add_binary_tile(1, 3, 3);
    // p

    copy_dest_values_init();
    copy_dest_values(3, 1);
    copy_dest_values_init();
    copy_dest_values(2, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, lr_t_bits);
    sqrt_tile_init();
    sqrt_tile(1);
    binop_with_scalar_tile_init();
    add_unary_tile(1, 0x33d6bf95);
    div_binary_tile_init();
    div_binary_tile(0, 1, 1);

    copy_tile_to_dst_init_short_with_dt(cb_v, cb_p);
    copy_tile(cb_p, 0, 0);

    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);

    // [C4:COMMIT]
    tile_regs_commit();
    tile_regs_wait();

    // [C5:PACK] DST → 출력 CB (reserve · pack · push)
    cb_reserve_back(cb_m_out, 1);
    pack_tile(2, cb_m_out);
    cb_push_back(cb_m_out, 1);
    cb_reserve_back(cb_v_out, 1);
    pack_tile(3, cb_v_out);
    cb_push_back(cb_v_out, 1);
    cb_reserve_back(cb_p_out, 1);
    pack_tile(0, cb_p_out);
    cb_push_back(cb_p_out, 1);

    // [C6:POP] 입력 CB 타일 해제
    cb_pop_front(cb_m, 1);
    cb_pop_front(cb_g, 1);
    cb_pop_front(cb_v, 1);
    cb_pop_front(cb_p, 1);

    // [C7:RELEASE] DST 레지스터 반납
    tile_regs_release();
  }
}
