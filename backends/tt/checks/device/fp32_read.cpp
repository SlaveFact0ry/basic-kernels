// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The reader of the float32 path checks (../iteration_variants.cpp, fp32_*): tiles i of x and y into circular buffers
// c_0 and c_1, for i from 0 to n_tiles - 1.
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d,
// tt_metal/programming_examples/eltwise_binary/kernels/dataflow/read_tiles.cpp (its loop, as in
// backends/tt/kernels/dataflow/op00_saxpy_naive_read.cpp). Modified for basic-kernels: the dataflow API's functions
// (cb_reserve_back, noc_async_read_page, ...) in place of its Noc and CircularBuffer objects, the tensors and arguments
// renamed, the comments rewritten.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
  const uint32_t x_address = get_arg_val<uint32_t>(0);
  const uint32_t y_address = get_arg_val<uint32_t>(1);
  const uint32_t n_tiles = get_arg_val<uint32_t>(2);
  constexpr auto x_args = TensorAccessorArgs<0>();
  constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
  const auto x = TensorAccessor(x_args, x_address);
  const auto y = TensorAccessor(y_args, y_address);
  for (uint32_t i = 0; i < n_tiles; i++) {
    cb_reserve_back(tt::CBIndex::c_0, 1);
    cb_reserve_back(tt::CBIndex::c_1, 1);
    noc_async_read_page(i, x, get_write_ptr(tt::CBIndex::c_0));
    noc_async_read_page(i, y, get_write_ptr(tt::CBIndex::c_1));
    noc_async_read_barrier();
    cb_push_back(tt::CBIndex::c_0, 1);
    cb_push_back(tt::CBIndex::c_1, 1);
  }
}
