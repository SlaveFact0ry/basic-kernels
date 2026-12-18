// The real runner of bk_tt (CONTEXT §7), which the launcher bk_tt executes (launcher.cpp; op.h lists the environment it
// sets). The shared driver (common/) implements the command line, the registry, the case files, the iteration rules
// and the exit codes; this file is the TT backend. The per-op host files (host/) are sources of this executable as
// well (backends/tt/CMakeLists.txt); the TT kernels (kernels/) are compiled by the TT runtime when a run builds them,
// from BK_TT_KERNEL_DIR.
//
// info opens the device (device.h). The runs are not there yet: the runs of passthrough, passthrough_bf16 and zeros,
// and every run on the iteration path, end with exit 1 without opening the device (a kernel's run after the checks of
// its registration against the case). list, describe, a stub and the errors of the command line, the registry and the
// case files need no device.
#include <cstdlib>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "bk/driver.h"
#include "bk/error.h"
#include "device.h"
#include "launch.h"
#include "op.h"

namespace bk::tt {
namespace {

std::string without_device(std::string_view what) {
  return std::string(what) + " needs the device, and bk_tt has no device side yet (no device was opened)";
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

  std::vector<HostTensor> run_direct(const Case&, Kind kind, const std::vector<HostTensor>&,
                                     const std::vector<HostTensor>&) override {
    throw Error(without_device("a run of " + std::string(kind_name(kind))));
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
    throw Error(without_device("a run on the iteration path"));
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

int main(int argc, char** argv) {
  if (std::getenv(bk::tt::kLaunchedVariable) == nullptr) {
    std::cerr << "bk_tt: error: start the runner through the launcher bk_tt (<build>/bin/bk_tt), which sets the "
                 "environment the TT library reads when it loads"
              << std::endl;
    return 1;
  }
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
