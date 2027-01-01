// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// op01_relu_fwd naive, the writer.
// Derived from tt-metal (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d,
// tt_metal/programming_examples/eltwise_binary/kernels/dataflow/write_tile.cpp. Modified for basic-kernels: the
// tensors and arguments are this op's.
// ============================================================================
// [KERNEL:WRITER] 출력 CB c_16 의 타일을 꺼내 DRAM 의 출력 텐서 out 에 쓴다
//   흐름 : CB c_16 → NoC → DRAM(out)
//   공통 : K1 K2 K3
//   미작성 : W1 W2 W3 W4 (타일 루프)
//   고유 : 없음
// ============================================================================
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
  // [K1:ARGS] 인자 수신 (런타임 / compile-time) — 호스트 SetRuntimeArgs 순서: 버퍼 주소 (첫 타일) + 타일 수
  const uint32_t out_addr = get_arg_val<uint32_t>(0);
  const uint32_t n_tiles = get_arg_val<uint32_t>(1);

  // [K2:CB] CB 식별 (인덱스 · 타일 크기 · 객체)
  constexpr uint32_t cb_out = tt::CBIndex::c_16;
  const uint32_t out_tile_bytes = get_tile_size(cb_out);

  // [K3:ADDR] NoC 주소 계산 (TensorAccessor · get_noc_addr 등)
  constexpr auto out_args = TensorAccessorArgs<0>();
  const auto out = TensorAccessor(out_args, out_addr);

  // [K2:CB] CB 식별 (인덱스 · 타일 크기 · 객체) — Noc / CircularBuffer 객체
  Noc noc;
  CircularBuffer cb_out_buf(cb_out);

  for (uint32_t i = 0; i < n_tiles; i++) {

    // [W1:WAIT] CB 타일 도착 대기
      cb_out_buf.wait_front(1);

      // [W2:WRITE] NoC 비동기 쓰기 (L1/CB → 원격) — page_id = 타일 번호
      noc.async_write(cb_out_buf, out, out_tile_bytes, {}, {.page_id = i});

      // [W3:BARRIER] 쓰기 완료 대기
      noc.async_write_barrier();

      // [W4:POP] CB 타일 해제
      cb_out_buf.pop_front(1);
  }
}
