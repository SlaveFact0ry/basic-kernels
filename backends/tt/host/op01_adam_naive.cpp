// p, g, m, v [one shape for all four]; p, m, v in place
#include <bit>
#include <vector>

#include "op.h"
using namespace tt::tt_metal;

static bk::Status build(bk::tt::OpCtx& c) {
  // [H4:BUFFER]
  const auto& p = c.in("p");
  const auto& g = c.in("g");
  const auto& m = c.in("m");
  const auto& v = c.in("v");

  // [H2:PROGRAM] 프로그램 생성
  Program program = CreateProgram();

  // [H3:CORES] 실행 코어 지정
  const CoreCoord core{0, 0};

// [H4:BUFFER] 디바이스 버퍼(DRAM/L1) 생성 - 타일 수
  const uint32_t n_tiles = p.num_tiles();

// [H6:CB] Circular Buffer 생성
  constexpr auto cb_p = tt::CBIndex::c_0;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * p.tile_bytes(), {{cb_p, p.format()}})
                          .set_page_size(cb_p, p.tile_bytes()));
  constexpr auto cb_g = tt::CBIndex::c_1;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * g.tile_bytes(), {{cb_g, g.format()}})
                          .set_page_size(cb_g, g.tile_bytes()));
  constexpr auto cb_m = tt::CBIndex::c_2;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * m.tile_bytes(), {{cb_m, m.format()}})
                          .set_page_size(cb_m, m.tile_bytes()));
  constexpr auto cb_v = tt::CBIndex::c_3;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * v.tile_bytes(), {{cb_v, v.format()}})
                          .set_page_size(cb_v, v.tile_bytes()));
  constexpr auto cb_p_out = tt::CBIndex::c_16;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * p.tile_bytes(), {{cb_p_out, p.format()}})
                          .set_page_size(cb_p_out, p.tile_bytes()));
  constexpr auto cb_m_out = tt::CBIndex::c_17;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * m.tile_bytes(), {{cb_m_out, m.format()}})
                          .set_page_size(cb_m_out, m.tile_bytes()));
  constexpr auto cb_v_out = tt::CBIndex::c_18;
  CreateCircularBuffer(program, core,
                       CircularBufferConfig(2 * v.tile_bytes(), {{cb_v_out, v.format()}})
                          .set_page_size(cb_v_out, v.tile_bytes()));

  // [H7:KERNEL] 커널 생성
  std::vector<uint32_t> read_args, write_args;
  TensorAccessorArgs(p.buffer()).append_to(read_args);
  TensorAccessorArgs(g.buffer()).append_to(read_args);
  TensorAccessorArgs(m.buffer()).append_to(read_args);
  TensorAccessorArgs(v.buffer()).append_to(read_args);
  TensorAccessorArgs(p.buffer()).append_to(write_args);
  TensorAccessorArgs(m.buffer()).append_to(write_args);
  TensorAccessorArgs(v.buffer()).append_to(write_args);
  using P = DataMovementProcessor;
  const DataMovementConfig reader{.processor = P::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = read_args};
  const DataMovementConfig writer{.processor = P::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = write_args};
  const KernelHandle read = CreateKernel(program, c.kernel_path("dataflow/op01_adam_naive_read.cpp"), core, reader);
  const KernelHandle write = CreateKernel(program, c.kernel_path("dataflow/op01_adam_naive_write.cpp"), core, writer);

  using Unpack = tt::tt_metal::UnpackToDestMode;
  std::vector<Unpack> unpack(NUM_CIRCULAR_BUFFERS, Unpack::Default);
  unpack[cb_p] = unpack[cb_m] = unpack[cb_v] = Unpack::UnpackToDestFp32;
  const ComputeConfig config{
      .math_fidelity = c.math_fidelity(), .fp32_dest_acc_en = true, .unpack_to_dest_mode = unpack};
  const KernelHandle compute = CreateKernel(program, c.kernel_path("compute/op01_adam_naive.cpp"), core, config);

// [H8:RTARGS] 런타임 인자 설정
  SetRuntimeArgs(program, read, core, {p.address(), g.address(), m.address(), v.address(), n_tiles});
  SetRuntimeArgs(program, write, core, {p.address(), m.address(), v.address(), n_tiles});
  SetRuntimeArgs(program, compute, core,
                 {n_tiles,
                  std::bit_cast<uint32_t>(c.param_f32("lr_t")),
                  std::bit_cast<uint32_t>(c.param_f32("one_minus_beta1")),
                  std::bit_cast<uint32_t>(c.param_f32("one_minus_beta2"))});
  c.add_program(std::move(program));
  return bk::Status::Ok;
}
// [HX:REGISTER]
BK_REGISTER_TT(op01_adam, naive, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .format = tt::DataFormat::Float16_b,
                .formats = {{"p", tt::DataFormat::Float32},
                            {"m", tt::DataFormat::Float32},
                            {"v", tt::DataFormat::Float32}}});
