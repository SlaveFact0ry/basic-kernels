// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// op00_saxpy naive, the reader: tiles i of x and y into circular buffers c_0 and c_1, for i from 0 to n_tiles - 1.
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d,
// tt_metal/programming_examples/eltwise_binary/kernels/dataflow/read_tiles.cpp. Modified for basic-kernels: the
// tensors and arguments renamed for saxpy, the comments rewritten.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
  const uint32_t x_addr = get_arg_val<uint32_t>(0);  // the tensors' first tiles (OpCtx Tensor::address)
  const uint32_t y_addr = get_arg_val<uint32_t>(1);
  const uint32_t n_tiles = get_arg_val<uint32_t>(2);

  constexpr uint32_t cb_x = tt::CBIndex::c_0;
  constexpr uint32_t cb_y = tt::CBIndex::c_1;
  const uint32_t tile_bytes = get_tile_size(cb_x);

  constexpr auto x_args = TensorAccessorArgs<0>();
  const auto x = TensorAccessor(x_args, x_addr);
  constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
  const auto y = TensorAccessor(y_args, y_addr);

  Noc noc;
  CircularBuffer cb_x_buf(cb_x);
  CircularBuffer cb_y_buf(cb_y);
  for (uint32_t i = 0; i < n_tiles; i++) {
    cb_x_buf.reserve_back(1);
    cb_y_buf.reserve_back(1);
    noc.async_read(x, cb_x_buf, tile_bytes, {.page_id = i}, {.offset_bytes = 0});
    noc.async_read(y, cb_y_buf, tile_bytes, {.page_id = i}, {.offset_bytes = 0});
    noc.async_read_barrier();
    cb_x_buf.push_back(1);
    cb_y_buf.push_back(1);
  }
}
