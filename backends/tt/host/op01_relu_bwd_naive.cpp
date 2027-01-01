// x [n, c, h, w] or [n, d], dout [same as x], dx [same as x]
#include "op.h"
using namespace tt::tt_metal;

static bk::Status build(bk::tt::OpCtx& c) {
  // [H4:BUFFER] 디바이스 버퍼(DRAM/L1) 생성 — 생성은 러너, 여기서는 핸들만 받음. 입력 x / 출력 out
  const auto& x = c.in("x");  // [n, c, h, w]
  const auto& dout = c.in("dout");  // [n, c, h, w]
  const auto& dx = c.out("dx");  // [n, c, h, w]

  // [H2:PROGRAM] 커맨드 큐 · 워크로드 · 프로그램 생성 — 프로그램만 (커맨드 큐 · 워크로드는 러너)
  Program program = CreateProgram();

  // [H3:CORES] 실행 코어 지정 — 단일 코어 (0, 0)
  const CoreCoord core{0, 0};  // host setting: the cores and how the tiles are split over them

  // [H4:BUFFER] 디바이스 버퍼(DRAM/L1) 생성 — 타일 수
  const uint32_t n_tiles = x.num_tiles();

  // [H6:CB] Circular Buffer 생성
  constexpr auto cb_x = tt::CBIndex::c_0;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * x.tile_bytes(), {{cb_x, x.format()}})
                          .set_page_size(cb_x, x.tile_bytes()));
  constexpr auto cb_dout = tt::CBIndex::c_1;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * dout.tile_bytes(), {{cb_dout, dout.format()}})
                          .set_page_size(cb_dout, dout.tile_bytes()));
  constexpr auto cb_dx = tt::CBIndex::c_16;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * dx.tile_bytes(), {{cb_dx, dx.format()}})
                          .set_page_size(cb_dx, dx.tile_bytes()));

  // [H7:KERNEL] 커널 생성
  std::vector<uint32_t> read_args, write_args;
  TensorAccessorArgs(x.buffer()).append_to(read_args);
  TensorAccessorArgs(dout.buffer()).append_to(read_args);
  TensorAccessorArgs(dx.buffer()).append_to(write_args);
  using P = DataMovementProcessor;  // processors and NoCs as in eltwise_binary
  const DataMovementConfig reader{.processor = P::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = read_args};
  const DataMovementConfig writer{.processor = P::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = write_args};
  const KernelHandle read = CreateKernel(program, c.kernel_path("dataflow/op01_relu_bwd_naive_read.cpp"), core, reader);
  const KernelHandle write = CreateKernel(program, c.kernel_path("dataflow/op01_relu_bwd_naive_write.cpp"), core, writer);

  const ComputeConfig config{.math_fidelity = c.math_fidelity(), .fp32_dest_acc_en = true};
  const KernelHandle compute = CreateKernel(program, c.kernel_path("compute/op01_relu_bwd_naive.cpp"), core, config);

  // [H8:RTARGS] 런타임 인자 설정
  SetRuntimeArgs(program, read, core, {x.address(), dout.address(), n_tiles});
  SetRuntimeArgs(program, write, core, {dx.address(), n_tiles});
  SetRuntimeArgs(program, compute, core, {n_tiles});
  c.add_program(std::move(program));
  return bk::Status::Ok;
}
// [HX:REGISTER]
BK_REGISTER_TT(op01_relu_bwd, naive, build,
                {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .format = tt::DataFormat::Float16_b});
