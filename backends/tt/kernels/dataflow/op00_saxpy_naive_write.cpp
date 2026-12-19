// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// op00_saxpy naive, the writer: each tile of circular buffer c_16 to tile i of y, for i from 0 to n_tiles - 1 (y is in
// place: tile i is written after the reader has read it).
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d,
// tt_metal/programming_examples/eltwise_binary/kernels/dataflow/write_tile.cpp. Modified for basic-kernels: the
// tensor and arguments renamed for saxpy, the comments rewritten.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
  const uint32_t y_addr = get_arg_val<uint32_t>(0);  // y's first tile (OpCtx Tensor::address)
  const uint32_t n_tiles = get_arg_val<uint32_t>(1);

  constexpr uint32_t cb_out = tt::CBIndex::c_16;
  const uint32_t tile_bytes = get_tile_size(cb_out);

  constexpr auto y_args = TensorAccessorArgs<0>();
  const auto y = TensorAccessor(y_args, y_addr);

  Noc noc;
  CircularBuffer cb_out_buf(cb_out);
  for (uint32_t i = 0; i < n_tiles; i++) {
    cb_out_buf.wait_front(1);
    noc.async_write(cb_out_buf, y, tile_bytes, {}, {.page_id = i});
    noc.async_write_barrier();
    cb_out_buf.pop_front(1);
  }
}
