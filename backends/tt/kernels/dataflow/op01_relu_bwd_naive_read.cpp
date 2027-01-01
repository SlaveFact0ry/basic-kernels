// x [n, c, h, w] or [n, d], dout [same as x], dx [same as x]
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
  // [K1:ARGS] 인자 수신 (런타임 / compile-time)
  const uint32_t x_addr = get_arg_val<uint32_t>(0);
  const uint32_t dout_addr = get_arg_val<uint32_t>(1);
  const uint32_t n_tiles = get_arg_val<uint32_t>(2);

  // [K2:CB] CB 식별 (인덱스 · 타일 크기 · 객체)
  constexpr uint32_t cb_x = tt::CBIndex::c_0;
  constexpr uint32_t cb_dout = tt::CBIndex::c_1;
  const uint32_t x_tile_bytes = get_tile_size(cb_x);
  const uint32_t dout_tile_bytes = get_tile_size(cb_dout);

  // [K3:ADDR] NoC 주소 계산 (TensorAccessor · get_noc_addr 등)
  constexpr auto x_args = TensorAccessorArgs<0>();
  const auto x = TensorAccessor(x_args, x_addr);
  constexpr auto dout_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
  const auto dout = TensorAccessor(dout_args, dout_addr);

  // [K2:CB] CB 식별
  Noc noc;
  CircularBuffer cb_x_buf(cb_x);
  CircularBuffer cb_dout_buf(cb_dout);

  for(uint32_t i = 0; i < n_tiles; i++){

    // [R1:RESERVE]
    cb_x_buf.reserve_back(1);
    cb_dout_buf.reserve_back(1);

    // [R2:READ] NoC 비동기 읽기 (원격 → L1/CB) — page_id = 타일 번호
    noc.async_read(x, cb_x_buf, x_tile_bytes, {.page_id = i}, {.offset_bytes = 0});
    noc.async_read(dout, cb_dout_buf, dout_tile_bytes, {.page_id = i}, {.offset_bytes = 0});

    // [R3:BARRIER]
    noc.async_read_barrier();
    // [R4:PUSH]
    cb_x_buf.push_back(1);
    cb_dout_buf.push_back(1);
  }
}
