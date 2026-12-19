// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The writer of the float32 path checks (../iteration_variants.cpp, fp32_*): each tile of circular buffer c_16 to tile
// i of y, for i from 0 to n_tiles - 1.
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d,
// tt_metal/programming_examples/eltwise_binary/kernels/dataflow/write_tile.cpp (its loop, as in
// backends/tt/kernels/dataflow/op00_saxpy_naive_write.cpp). Modified for basic-kernels: the dataflow API's functions
// (cb_wait_front, noc_async_write_page, ...) in place of its Noc and CircularBuffer objects, the tensor and arguments
// renamed, the comments rewritten.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
  const uint32_t y_address = get_arg_val<uint32_t>(0);
  const uint32_t n_tiles = get_arg_val<uint32_t>(1);
  constexpr auto y_args = TensorAccessorArgs<0>();
  const auto y = TensorAccessor(y_args, y_address);
  for (uint32_t i = 0; i < n_tiles; i++) {
    cb_wait_front(tt::CBIndex::c_16, 1);
    noc_async_write_page(i, y, get_read_ptr(tt::CBIndex::c_16));
    noc_async_write_barrier();
    cb_pop_front(tt::CBIndex::c_16, 1);
  }
}
