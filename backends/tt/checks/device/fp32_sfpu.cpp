// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The compute kernel of the float32 path checks (../iteration_variants.cpp, fp32_*): for each tile, x (circular buffer
// c_0) and y (c_1) unpacked into destination registers 0 and 1 (copy_tile), then one SFPU operation chosen at compile
// time, its result packed into c_16 (register 0; register 1 for BK_FP32_SFPU_COPY):
//   BK_FP32_COPY        none: x unpacked and packed again
//   BK_FP32_SFPU_COPY   x through the SFPU's registers, from register 0 to register 1 (copy_dest_values, Float32)
//   BK_FP32_ADD         x + y (add_binary_tile)
//   BK_FP32_MUL         x * y (mul_binary_tile)
//   BK_FP32_MUL_SCALAR  x * a, a a float32 runtime argument (mul_unary_tile)
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d:
// the loop of tt_metal/programming_examples/eltwise_binary/kernels/compute/tiles_add.cpp, with the tile copies and
// SFPU operations of tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp (as in
// backends/tt/kernels/compute/op00_saxpy_naive.cpp). Modified for basic-kernels: add_tiles replaced by copy_tile of x
// and y and one operation chosen by a define, the packed register chosen with it; the comments rewritten.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
  const uint32_t n_tiles = get_arg_val<uint32_t>(0);
  const uint32_t a_bits = get_arg_val<uint32_t>(1);  // a, the float32's bits
  constexpr auto cb_x = tt::CBIndex::c_0;
  constexpr auto cb_y = tt::CBIndex::c_1;
  constexpr auto cb_out = tt::CBIndex::c_16;
  init_sfpu(cb_x, cb_out);
  for (uint32_t i = 0; i < n_tiles; i++) {
    cb_wait_front(cb_x, 1);
    cb_wait_front(cb_y, 1);
    tile_regs_acquire();
    copy_tile_init(cb_x);
    copy_tile(cb_x, 0, 0);
    copy_tile_init(cb_y);
    copy_tile(cb_y, 0, 1);
#if defined(BK_FP32_SFPU_COPY)
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 1);
    constexpr uint32_t result = 1;
#else
    constexpr uint32_t result = 0;
#endif
#if defined(BK_FP32_ADD)
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
#elif defined(BK_FP32_MUL)
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
#elif defined(BK_FP32_MUL_SCALAR)
    binop_with_scalar_tile_init();
    mul_unary_tile(0, a_bits);
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(result, cb_out);
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_x, 1);
    cb_pop_front(cb_y, 1);
    tile_regs_release();
  }
  (void)a_bits;
}
