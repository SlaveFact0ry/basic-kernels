// x [n, c, h, w] or [n, d], out [same as x]
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
  // [K1:ARGS] 인자 수신 (런타임 / compile-time) — 호스트 SetRuntimeArgs 순서: 버퍼 주소 (첫 타일) + 타일 수
  const uint32_t x_addr = get_arg_val<uint32_t>(0);
  const uint32_t n_tiles = get_arg_val<uint32_t>(1);

  // [K2:CB] CB 식별 (인덱스 · 타일 크기 · 객체)
  constexpr uint32_t cb_x = tt::CBIndex::c_0;
  const uint32_t tile_size_bytes = get_tile_size(cb_x);

  // [K3:ADDR] NoC 주소 계산 (TensorAccessor · get_noc_addr 등)
  constexpr auto x_args = TensorAccessorArgs<0>();
  const auto x = TensorAccessor(x_args, x_addr);

  // [K2:CB] CB 식별 (인덱스 · 타일 크기 · 객체) — Noc / CircularBuffer 객체
  Noc noc;
  CircularBuffer cb_x_buf(cb_x);

  for (uint32_t i = 0; i < n_tiles; i++){

    // [R1:RESERVE] CB 쓰기 공간 확보
    cb_x_buf.reserve_back(1);

    // [R2:READ] NoC 비동기 읽기 (원격 → L1/CB) — page_id = 타일 번호
    noc.async_read(x, cb_x_buf, tile_size_bytes, {.page_id = i}, {.offset_bytes = 0});

    // [R3:BARRIER] 읽기 완료 대기
    noc.async_read_barrier();
    // [R4:PUSH] CB 에 타일 공개
    cb_x_buf.push_back(1);

  }

}
