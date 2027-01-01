// ============================================================================
// [HOST] op01_relu_fwd naive — out = max(x, 0) 을 타일 단위로 계산하는 단일 코어 변형
//   흐름 : DRAM(x) → reader → CB c_0 → compute → CB c_16 → writer → DRAM(out)
//   공통 : H2 H3 H4 H6 H7 H8 H9 | HX:REGISTER
//   생략 : H1 H5 H10 H11 (러너 담당 — backends/tt/op.h 의 OpCtx)
//   고유 : 없음 (입력 1개 · 출력 1개의 reader · compute · writer 표준 골격)
// ============================================================================
#include "op.h"
using namespace tt::tt_metal;

static bk::Status build(bk::tt::OpCtx& c) {
  // [H4:BUFFER] 디바이스 버퍼(DRAM/L1) 생성 — 생성은 러너, 여기서는 핸들만 받음. 입력 x / 출력 out
  const auto& x = c.in("x");  // [n, c, h, w]
  const auto& out = c.out("out");  // [n, c, h, w]

  // [H2:PROGRAM] 커맨드 큐 · 워크로드 · 프로그램 생성 — 프로그램만 (커맨드 큐 · 워크로드는 러너)
  Program program = CreateProgram();

  // [H3:CORES] 실행 코어 지정 — 단일 코어 (0, 0)
  const CoreCoord core{0, 0};

  // [H4:BUFFER] 디바이스 버퍼(DRAM/L1) 생성 — 타일 수
  const uint32_t n_tiles = x.num_tiles();

  // [H6:CB] Circular Buffer 생성 — host setting: CB 를 둘 텐서와 크기 (각 타일 2개). 입력 c_0 / 출력 c_16
  constexpr auto cb_x = tt::CBIndex::c_0;
  CreateCircularBuffer(program, core,
                      CircularBufferConfig(2 * x.tile_bytes(), {{cb_x, x.format()}})
                      .set_page_size(cb_x, x.tile_bytes()));
  constexpr auto cb_out = tt::CBIndex::c_16;
  CreateCircularBuffer(program, core,
                      CircularBufferConfig(2 * out.tile_bytes(), {{cb_out, out.format()}})
                      .set_page_size(cb_out, out.tile_bytes()));

  // [H7:KERNEL] 커널 생성 (compile-time 인자 포함) — reader: RISCV_0 / writer: RISCV_1, TensorAccessorArgs 1개씩
  std::vector<uint32_t> read_args, write_args;
  TensorAccessorArgs(x.buffer()).append_to(read_args);
  TensorAccessorArgs(out.buffer()).append_to(write_args);
  using P = DataMovementProcessor;
  const DataMovementConfig reader{.processor = P::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = read_args};
  const DataMovementConfig writer{.processor = P::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = write_args};
  const KernelHandle read = CreateKernel(program, c.kernel_path("dataflow/op01_relu_fwd_naive_read.cpp"), core, reader);
  const KernelHandle write = CreateKernel(program, c.kernel_path("dataflow/op01_relu_fwd_naive_write.cpp"), core, writer);
  // [H7:KERNEL] 커널 생성 (compile-time 인자 포함) — compute: host setting: float32 DST 레지스터 (fp32_dest_acc_en)
  const ComputeConfig config{.math_fidelity = c.math_fidelity(), .fp32_dest_acc_en = true};
  const KernelHandle compute = CreateKernel(program, c.kernel_path("compute/op01_relu_fwd_naive.cpp"), core, config);

  // [H8:RTARGS] 런타임 인자 설정 — 커널이 get_arg_val 로 읽는 순서대로. address() 는 첫 타일의 주소
  SetRuntimeArgs(program, read, core, {x.address(), n_tiles});
  SetRuntimeArgs(program, write, core, {out.address(), n_tiles});
  SetRuntimeArgs(program, compute, core, {n_tiles});
  // [H9:RUN] 프로그램 실행 — 러너에 프로그램을 넘김 (enqueue · Finish 는 러너)
  c.add_program(std::move(program));
  return bk::Status::Ok;
}
// [HX:REGISTER] 변형 등록 — host setting: 포맷 · math fidelity · view · padding (backends/tt/op.h 의 VariantInfo)
BK_REGISTER_TT(op01_relu_fwd, naive, build,
                {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .format = tt::DataFormat::Float16_b});
