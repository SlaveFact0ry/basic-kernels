// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// op00_saxpy naive, the compute kernel: for each tile, y = a * x + y on the SFPU, in float32 in the destination
// registers (ComputeConfig fp32_dest_acc_en), x and y read from circular buffers c_0 and c_1 and the result packed into
// c_16 in its format (Float16_b: one rounding, at the pack). With float32 destination registers the pack rounds to
// nearest with ties away from zero (observed on this kernel, firmware bundle 19.11.0, KMD 2.9.0;
// tests/test_tt_device.py pins it).
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d:
// the loop of tt_metal/programming_examples/eltwise_binary/kernels/compute/tiles_add.cpp, with the tile copies and SFPU
// operations of tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp. Modified for
// basic-kernels: add_tiles replaced by copy_tile of x and y, mul_unary_tile by a and add_binary_tile; the comments
// rewritten.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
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
    copy_tile(cb_x, 0, 0);  // x into destination register 0
    copy_tile_init(cb_y);
    copy_tile(cb_y, 0, 1);  // y into 1
    binop_with_scalar_tile_init();
    mul_unary_tile(0, a_bits);  // 0: a * x
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);  // 0: a * x + y
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out);
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_x, 1);
    cb_pop_front(cb_y, 1);
    tile_regs_release();
  }
}
