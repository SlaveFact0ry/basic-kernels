// The runner of bk_tt (CONTEXT §7): a shared library that the launcher bk_tt loads once it has set the environment
// (launcher.cpp; op.h lists the environment), entered through bk_tt_main (launch.h). The shared driver (common/)
// implements the command line, the registry, the case files, the iteration rules and the exit codes; this file is the
// TT backend. The per-op host files (host/) are sources of this library as well (backends/tt/CMakeLists.txt); the TT
// kernels (kernels/) are compiled by the TT runtime when a run builds them, from BK_TT_KERNEL_DIR.
//
// info opens the device (device.h), and so do the runs of passthrough, passthrough_bf16 and zeros (run_direct): the
// device buffers of buffer.h, the tiles of layout.h. A run on the iteration path (a kernel, or any kind under
// --selftest skip-op) is not implemented in this runner yet: it ends with exit 1 without opening the device (a
// kernel's run after the checks of its registration against the case). list, describe, a stub and the errors of the
// command line, the registry and the case files need no device.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "bk/driver.h"
#include "bk/error.h"
#include "buffer.h"
#include "device.h"
#include "launch.h"
#include "layout.h"
#include "op.h"

namespace bk::tt {
namespace {

// The device format of a tensor of a run of the runner's own kinds: every float32 tensor Float32, or Float16_b for
// passthrough_bf16 (describe), every int32 tensor Int32 (op.h, the labels).
DataFormat direct_format(Kind kind, Dtype dtype) {
  if (dtype == Dtype::I32) return DataFormat::Int32;
  return kind == Kind::PassthroughBf16 ? DataFormat::Float16_b : DataFormat::Float32;
}

class TtBackend final : public Backend {
 public:
  // Opens the device, reads its facts, closes it, then prints them (device.h).
  void info(std::ostream& out) override {
    Device device;
    std::ostringstream facts;
    write_info(device, facts);
    device.close();
    out << facts.str();
  }

  // Every tensor's tiles are made before the device is opened, so that a value its format cannot hold (a Float16_b
  // tensor's value that bfloat16 does not represent exactly) ends the run without it. Then one buffer per input, in
  // the order of the case, and per output that is not in place (buffer.h: zeros, guards), the inputs written, every
  // output buffer written with its expected values (passthrough, passthrough_bf16) or zeros, and read back.
  std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                     const std::vector<HostTensor>& expected) override {
    std::vector<TensorLayout> input_layouts, output_layouts;
    std::vector<std::vector<std::byte>> input_tiles, output_tiles;
    for (size_t i = 0; i < case_.inputs().size(); ++i) {
      const InputEntry& entry = case_.inputs()[i];
      input_layouts.emplace_back(entry.shape, View::LastTwo, direct_format(kind, entry.dtype));
      input_tiles.push_back(tilize(inputs[i], input_layouts.back(), 0.0, entry.name));
    }
    for (size_t i = 0; i < case_.expected().size(); ++i) {
      const ExpectedEntry& entry = case_.expected()[i];
      output_layouts.emplace_back(entry.shape, View::LastTwo, direct_format(kind, Dtype::F32));
      output_tiles.push_back(kind == Kind::Zeros ? std::vector<std::byte>(output_layouts.back().bytes())
                                                 : tilize(expected[i], output_layouts.back(), 0.0, entry.name));
    }

    Device device;
    std::vector<HostTensor> outputs;
    {
      std::vector<DeviceBuffer> buffers;  // destroyed before the device is closed
      buffers.reserve(case_.inputs().size() + case_.expected().size());
      std::vector<size_t> output_buffer;
      for (size_t i = 0; i < case_.inputs().size(); ++i) {
        const std::string& name = case_.inputs()[i].name;
        buffers.emplace_back(device, input_layouts[i], buffers.size(),
                             case_.in_place(name) ? "in-place tensor" : "input", name);
        buffers.back().write(input_tiles[i]);
      }
      for (const ExpectedEntry& entry : case_.expected()) {
        const auto& in = case_.inputs();
        const auto shared =
            std::find_if(in.begin(), in.end(), [&entry](const InputEntry& input) { return input.name == entry.name; });
        if (shared != in.end()) {
          output_buffer.push_back(static_cast<size_t>(shared - in.begin()));
        } else {
          output_buffer.push_back(buffers.size());
          buffers.emplace_back(device, output_layouts[output_buffer.size() - 1], buffers.size(), "output", entry.name);
        }
      }
      for (size_t i = 0; i < case_.expected().size(); ++i) {
        DeviceBuffer& buffer = buffers[output_buffer[i]];
        buffer.write(output_tiles[i]);
        outputs.push_back(untilize(buffer.read(), output_layouts[i]));
      }
    }
    device.close();
    return outputs;
  }

  std::unique_ptr<Iterations> open_iterations(const Case& case_, const Variant& variant, const std::vector<HostTensor>&,
                                              const RunArgs&) override {
    if (variant.registration != nullptr) {  // a kernel: its registration against the case, before the device
      const auto& registration = dynamic_cast<const Registration&>(*variant.registration);
      std::string problems;
      for (const std::string& problem : case_problems(registration.fields, case_)) {
        problems += (problems.empty() ? "" : "; ") + problem;
      }
      if (!problems.empty()) throw Error(variant.op + " " + variant.variant + ": " + problems);
    }
    throw Error(variant.op + " " + variant.variant +
                ": a run on the iteration path (a kernel, or --selftest skip-op) is not implemented in this runner yet "
                "(no device was opened)");
  }

  // kind; for every kind but stub, math_fidelity ("none" for the runner's own kinds, which have no compute kernel),
  // format (the float32 tensors'; an int32 tensor is Int32), format.<tensor> (registered ones), view and
  // padding.<tensor> (registered ones; every other tensor's padding is 0). A stub has no device tensors.
  Description describe(const Variant& variant) const override {
    Description lines{{"kind", std::string(kind_name(variant.kind))}};
    if (variant.kind == Kind::Stub) return lines;
    if (variant.kind != Kind::Kernel) {
      lines.emplace_back("math_fidelity", "none");
      lines.emplace_back(
          "format", format_name(variant.kind == Kind::PassthroughBf16 ? DataFormat::Float16_b : DataFormat::Float32));
      lines.emplace_back("view", view_name(View::LastTwo));
      return lines;
    }
    // The start-up checks have refused a registration without a valid math fidelity and format.
    const VariantInfo& info = dynamic_cast<const Registration&>(*variant.registration).fields;
    lines.emplace_back("math_fidelity", fidelity_name(*info.math_fidelity));
    lines.emplace_back("format", format_name(*info.format));
    for (const TensorFormat& entry : info.formats) {
      lines.emplace_back("format." + std::string(entry.tensor), format_name(entry.format));
    }
    lines.emplace_back("view", view_name(info.view));
    for (const TensorPadding& entry : info.padding) {
      lines.emplace_back("padding." + std::string(entry.tensor), padding_text(entry.value));
    }
    return lines;
  }
};

}  // namespace
}  // namespace bk::tt

// The runner's entry (launch.h), which the launcher calls once it has set the environment and loaded this library.
extern "C" int bk_tt_main(int argc, char** argv) {
  bk::tt::TtBackend backend;
  return bk::run_runner(argc, argv,
                        {.backend = "tt",
                         .ops_bit = bk::kTt,
                         .device_timer = "tt_device_profiler",
                         .spec = false,
                         .drop_barrier = false,
                         .measure = false,  // --measure is a usage error: no performance state, no busy work here
                         .describe = true},
                        backend);
}
