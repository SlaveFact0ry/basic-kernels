// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// op00_saxpy naive (CONTEXT §5): y = a * x + y on bfloat16 tiles on one Tensix core, by kernels/dataflow/
// op00_saxpy_naive_{read,write}.cpp and kernels/compute/op00_saxpy_naive.cpp. Derived from tt-metal
// (https://github.com/tenstorrent/tt-metal), commit 8b98410e730bb504fea43a88609756e34821d91d,
// tt_metal/programming_examples/eltwise_binary/eltwise_binary.cpp (its circular buffers, kernels, processors, NoCs);
// modified for basic-kernels: device, buffers and transfers are the runner's (backends/tt/op.h), the compute kernel's
// configuration and arguments saxpy's. "host setting" marks what the variant's author chooses.
#include <bit>

#include "op.h"
using namespace tt::tt_metal;

static bk::Status build(bk::tt::OpCtx& c) {
  const auto& x = c.in("x");
  const auto& y = c.out("y");  // in place
  const CoreCoord core{0, 0};  // host setting: the cores and how the tiles are split over them (all on one here)
  const uint32_t n_tiles = x.num_tiles(), tile = x.tile_bytes();
  Program program = CreateProgram();
  for (const tt::CBIndex cb : {tt::CBIndex::c_0, tt::CBIndex::c_1, tt::CBIndex::c_16}) {  // x, y, the result
    // host setting: 2 tiles each
    CreateCircularBuffer(program, core, CircularBufferConfig(2 * tile, {{cb, x.format()}}).set_page_size(cb, tile));
  }
  std::vector<uint32_t> read_args, write_args;
  TensorAccessorArgs(x.buffer()).append_to(read_args);
  TensorAccessorArgs(y.buffer()).append_to(read_args);
  TensorAccessorArgs(y.buffer()).append_to(write_args);
  using P = DataMovementProcessor;  // processors and NoCs as in eltwise_binary
  const DataMovementConfig reader{.processor = P::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = read_args};
  const DataMovementConfig writer{.processor = P::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = write_args};
  const KernelHandle read = CreateKernel(program, c.kernel_path("dataflow/op00_saxpy_naive_read.cpp"), core, reader);
  const KernelHandle write = CreateKernel(program, c.kernel_path("dataflow/op00_saxpy_naive_write.cpp"), core, writer);
  const KernelHandle compute = CreateKernel(
      program, c.kernel_path("compute/op00_saxpy_naive.cpp"), core,
      ComputeConfig{.math_fidelity = c.math_fidelity(), .fp32_dest_acc_en = true});  // host setting: float32 registers
  SetRuntimeArgs(program, read, core, {x.address(), y.address(), n_tiles});          // address(): the first tile's
  SetRuntimeArgs(program, write, core, {y.address(), n_tiles});
  SetRuntimeArgs(program, compute, core, {n_tiles, std::bit_cast<uint32_t>(c.param_f32("a"))});
  c.add_program(std::move(program));
  return bk::Status::Ok;
}
// HiFi4: eltwise_binary's and the pinned default. The arithmetic is the SFPU's, which the math fidelity (the passes of
// the FPU's multiplier) does not change; the registration states it all the same (backends/tt/op.h).
BK_REGISTER_TT(op00_saxpy, naive, build,
               {.precision = "bf16",
                .deterministic = true,
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .format = tt::DataFormat::Float16_b});
