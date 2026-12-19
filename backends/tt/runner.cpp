// The runner of bk_tt (CONTEXT §7): a shared library that the launcher bk_tt loads once it has set the environment
// (launcher.cpp; op.h lists the environment), entered through bk_tt_main (launch.h). The shared driver (common/)
// implements the command line, the registry, the case files, the iteration rules and the exit codes; this file is the
// TT backend. The per-op host files (host/) are sources of this library as well (backends/tt/CMakeLists.txt); the TT
// kernels (kernels/) are compiled by the TT runtime when a run builds them, from BK_TT_KERNEL_DIR.
//
// info opens the device (device.h), and so do the runs of passthrough, passthrough_bf16 and zeros (run_direct): the
// device buffers of buffer.h, the tiles of layout.h; and a run on the iteration path (iterations.h: a kernel, or any
// kind under --selftest skip-op). list, describe, a stub and the errors of the command line, the registry and the case
// files need no device.
//
// The device profiler, the timer of a kernel's run (tt_device_profiler), is on in a timed kernel run alone: its
// variables are read when the TT runtime starts, as the device is first opened, so the runner sets them just before
// (set_device_profiler), and clears them for every other command.
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "bk/driver.h"
#include "bk/error.h"
#include "buffer.h"
#include "device.h"
#include "iterations.h"
#include "launch.h"
#include "layout.h"
#include "op.h"
#include "run_files.h"

namespace bk::tt {
namespace {

// The device profiler's variables (rtoptions.cpp at the pinned commit): on, its records post-processed in C++, and read
// in the middle of a run, which experimental::GetLatestProgramsPerfData needs to give each read's programs.
constexpr const char* kProfilerVariables[] = {"TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER_CPP_POST_PROCESS",
                                              "TT_METAL_PROFILER_MID_RUN_DUMP"};

// Sets them to 1 (on), or removes them, before the device is opened.
void set_device_profiler(bool on) {
  for (const char* name : kProfilerVariables) {
    if (on) {
      setenv(name, "1", 1);
    } else {
      unsetenv(name);
    }
  }
}

// A kernel's run with DPRINT or the watcher on: they add code to every kernel and change its time, and DPRINT writes
// where the runner does not look. Any variable named TT_METAL_DPRINT* or TT_METAL_WATCHER* refuses it.
void refuse_debug_tools(const Variant& variant) {
  for (char** entry = environ; *entry != nullptr; ++entry) {
    const std::string_view name = std::string_view(*entry).substr(0, std::string_view(*entry).find('='));
    if (name.starts_with("TT_METAL_DPRINT") || name.starts_with("TT_METAL_WATCHER")) {
      throw Error(variant.op + " " + variant.variant + ": " + std::string(name) +
                  " is set: a kernel's run is refused with the TT runtime's DPRINT or watcher on (they add code to "
                  "every kernel and change its time); unset it");
    }
  }
}

// The int32 tensors of the ops (the labels: ref/case_spec.py), whose format is Int32 unless a kernel registers
// another: describe names them, so that it states every tensor's format. tests/test_registry.py compares this list
// with the cases.
constexpr std::pair<std::string_view, std::string_view> kInt32Tensors[] = {{"op02_softmax_ce", "t"}};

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
    set_device_profiler(false);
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
                                     const std::vector<HostTensor>& expected, const RunArgs& args) override {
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

    set_device_profiler(false);
    RunFiles files(args.out_dir);  // declared before the device: removed after it is closed, unless kept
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
    files.keep();
    return outputs;
  }

  std::unique_ptr<Iterations> open_iterations(const Case& case_, const Variant& variant,
                                              const std::vector<HostTensor>& inputs, const RunArgs& args) override {
    if (variant.registration != nullptr) {  // a kernel: its registration against the case, before the device
      const auto& registration = dynamic_cast<const Registration&>(*variant.registration);
      std::string problems;
      for (const std::string& problem : case_problems(registration.fields, case_)) {
        problems += (problems.empty() ? "" : "; ") + problem;
      }
      if (!problems.empty()) throw Error(variant.op + " " + variant.variant + ": " + problems);
      refuse_debug_tools(variant);
    }
    set_device_profiler(variant.registration != nullptr && args.selftest != Selftest::SkipOp);
    return open_tt_iterations(case_, variant, inputs, args);
  }

  // kind; for every kind but stub, math_fidelity ("none" for the runner's own kinds, which have no compute kernel),
  // format (the float32 tensors'), format.<tensor> (the registered ones, then every int32 tensor of the op that has
  // none registered: Int32, kInt32Tensors), view and padding.<tensor> (registered ones; every other tensor's padding is
  // 0). Every tensor's format is thus stated. A stub has no device tensors.
  Description describe(const Variant& variant) const override {
    Description lines{{"kind", std::string(kind_name(variant.kind))}};
    if (variant.kind == Kind::Stub) return lines;
    std::vector<TensorFormat> formats;
    if (variant.kind != Kind::Kernel) {
      lines.emplace_back("math_fidelity", "none");
      lines.emplace_back(
          "format", format_name(variant.kind == Kind::PassthroughBf16 ? DataFormat::Float16_b : DataFormat::Float32));
    } else {
      // The start-up checks have refused a registration without a valid math fidelity and format.
      const VariantInfo& info = dynamic_cast<const Registration&>(*variant.registration).fields;
      lines.emplace_back("math_fidelity", fidelity_name(*info.math_fidelity));
      lines.emplace_back("format", format_name(*info.format));
      formats = info.formats;
    }
    for (const TensorFormat& entry : formats) {
      lines.emplace_back("format." + std::string(entry.tensor), format_name(entry.format));
    }
    for (const auto& [op, tensor] : kInt32Tensors) {
      const bool registered = std::any_of(formats.begin(), formats.end(),
                                          [tensor](const TensorFormat& entry) { return entry.tensor == tensor; });
      if (op == variant.op && !registered) lines.emplace_back("format." + std::string(tensor), "Int32");
    }
    if (variant.kind != Kind::Kernel) {
      lines.emplace_back("view", view_name(View::LastTwo));
      return lines;
    }
    const VariantInfo& info = dynamic_cast<const Registration&>(*variant.registration).fields;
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
                         .describe = true,
                         .power_state = false},  // no NVML: timing.json has no "measure", power_state, comparable
                        backend);
}
