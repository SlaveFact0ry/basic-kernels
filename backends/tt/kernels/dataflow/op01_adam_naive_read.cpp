// p, g, m, v [one shape for all four]; p, m, v in place
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
// [K1:ARGS]
  const uint32_t p_addr = get_arg_val<uint32_t>(0);
  const uint32_t g_addr = get_arg_val<uint32_t>(1);
  const uint32_t m_addr = get_arg_val<uint32_t>(2);
  const uint32_t v_addr = get_arg_val<uint32_t>(3);
  const uint32_t n_tiles = get_arg_val<uint32_t>(4);

// [K2:CB]
  constexpr uint32_t cb_p = tt::CBIndex::c_0;
  constexpr uint32_t cb_g = tt::CBIndex::c_1;
  constexpr uint32_t cb_m = tt::CBIndex::c_2;
  constexpr uint32_t cb_v = tt::CBIndex::c_3;
  const uint32_t p_tile_bytes = get_tile_size(cb_p);
  const uint32_t g_tile_bytes = get_tile_size(cb_g);
  const uint32_t m_tile_bytes = get_tile_size(cb_m);
  const uint32_t v_tile_bytes = get_tile_size(cb_v);

  // [K3:ADDR]
  constexpr auto p_args = TensorAccessorArgs<0>();
  const auto p = TensorAccessor(p_args, p_addr);
  constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
  const auto g = TensorAccessor(g_args, g_addr);
  constexpr auto m_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
  const auto m = TensorAccessor(m_args, m_addr);
  constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
  const auto v = TensorAccessor(v_args, v_addr);

  // [K2:CB]
  Noc noc;
  CircularBuffer cb_p_buf(cb_p);
  CircularBuffer cb_g_buf(cb_g);
  CircularBuffer cb_m_buf(cb_m);
  CircularBuffer cb_v_buf(cb_v);

  for(uint32_t i = 0; i < n_tiles; i++){

    // [R1:RESERVE]
    cb_p_buf.reserve_back(1);
    cb_g_buf.reserve_back(1);
    cb_m_buf.reserve_back(1);
    cb_v_buf.reserve_back(1);

    // [R2:READ] NoC 비동기 읽기 (원격 → L1/CB) — page_id = 타일 번호
    noc.async_read(p, cb_p_buf, p_tile_bytes, {.page_id = i}, {.offset_bytes = 0});
    noc.async_read(g, cb_g_buf, g_tile_bytes, {.page_id = i}, {.offset_bytes = 0});
    noc.async_read(m, cb_m_buf, m_tile_bytes, {.page_id = i}, {.offset_bytes = 0});
    noc.async_read(v, cb_v_buf, v_tile_bytes, {.page_id = i}, {.offset_bytes = 0});

    // [R3:BARRIER]
    noc.async_read_barrier();

    // [R4:PUSH]
    cb_p_buf.push_back(1);
    cb_g_buf.push_back(1);
    cb_m_buf.push_back(1);
    cb_v_buf.push_back(1);
  }
}
