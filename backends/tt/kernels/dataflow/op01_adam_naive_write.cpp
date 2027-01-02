// p, g, m, v [one shape for all four]; p, m, v in place
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
  // [K1:ARGS]
  const uint32_t p_addr = get_arg_val<uint32_t>(0);
  const uint32_t m_addr = get_arg_val<uint32_t>(1);
  const uint32_t v_addr = get_arg_val<uint32_t>(2);
  const uint32_t n_tiles = get_arg_val<uint32_t>(3);

  // [K2:CB]
  constexpr uint32_t cb_p_out = tt::CBIndex::c_16;
  constexpr uint32_t cb_m_out = tt::CBIndex::c_17;
  constexpr uint32_t cb_v_out = tt::CBIndex::c_18;
  const uint32_t p_tile_bytes = get_tile_size(cb_p_out);
  const uint32_t m_tile_bytes = get_tile_size(cb_m_out);
  const uint32_t v_tile_bytes = get_tile_size(cb_v_out);

  // [K3:ADDR]
  constexpr auto p_args = TensorAccessorArgs<0>();
  const auto p = TensorAccessor(p_args, p_addr);
  constexpr auto m_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
  const auto m = TensorAccessor(m_args, m_addr);
  constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
  const auto v = TensorAccessor(v_args, v_addr);

  // [K2:CB]
  Noc noc;
  CircularBuffer cb_p_out_buf(cb_p_out);
  CircularBuffer cb_m_out_buf(cb_m_out);
  CircularBuffer cb_v_out_buf(cb_v_out);

  for(uint32_t i = 0; i < n_tiles; i++){

    // [W1:WAIT] CB 타일 도착 대기
    cb_p_out_buf.wait_front(1);
    cb_m_out_buf.wait_front(1);
    cb_v_out_buf.wait_front(1);

    // [W2:WRITE] NoC 비동기 쓰기 (L1/CB → 원격) — page_id = 타일 번호
    noc.async_write(cb_p_out_buf, p, p_tile_bytes, {}, {.page_id = i});
    noc.async_write(cb_m_out_buf, m, m_tile_bytes, {}, {.page_id = i});
    noc.async_write(cb_v_out_buf, v, v_tile_bytes, {}, {.page_id = i});

    // [W3:BARRIER] 쓰기 완료 대기
    noc.async_write_barrier();

    // [W4:POP] CB 타일 해제
    cb_p_out_buf.pop_front(1);
    cb_m_out_buf.pop_front(1);
    cb_v_out_buf.pop_front(1);

  }
}
