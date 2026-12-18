// bk_vk, the Vulkan runner (CONTEXT §7). The shared driver (common/) implements the command line, the registry, the
// case files, the iteration rules and the exit codes; this file is the Vulkan backend, on the wrapper in vk/. The
// per-op host files (host/) are sources of this executable as well, and the shaders (shaders/) are compiled into
// BK_VK_SHADER_DIR (backends/vulkan/CMakeLists.txt).
//
// So far bk_vk runs `list`, `info`, the stubs, and passthrough and zeros on the device. The iteration path (a kernel
// variant, every kind under --selftest skip-op) and --spec are not implemented in this runner yet: such a run exits 1
// saying so, after the case is read and before the device is opened.
//
// BK_VK_VALIDATION=1 turns on the Vulkan validation layer with synchronisation validation (vk/context.h): every
// message goes to stderr as one line, and any message ends the command with exit 1, checked once the device of the
// command is closed, so that the messages of its destruction count as well.
#include <iostream>
#include <memory>
#include <sstream>

#include "bk/driver.h"
#include "bk/error.h"
#include "bk/registry.h"
#include "op.h"
#include "run_buffers.h"
#include "vk/context.h"

namespace bk::vk {
namespace {

class VkBackend final : public Backend {
 public:
  explicit VkBackend(ValidationLog& log) : log_(log) {}

  void info(std::ostream& out) override {
    std::ostringstream facts;
    {
      const Context context(log_);
      context.info(facts);
    }  // closed: a message of its destruction is counted before the check
    log_.check();
    out << facts.str();
  }

  std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                     const std::vector<HostTensor>& expected) override {
    std::vector<HostTensor> outputs;
    {
      Device device(log_);  // declared first: closed after the buffers are freed
      RunBuffers buffers(device, case_, inputs);
      for (size_t i = 0; i < case_.expected().size(); ++i) {
        GuardedBuffer& output = buffers.output(case_.expected()[i].name);
        if (kind == Kind::Passthrough) {
          output.upload(expected[i].data);  // through a staging buffer: one copy to the device
        } else {
          output.fill_zero();  // an in-place output holds its input until now
        }
      }
      for (const ExpectedEntry& entry : case_.expected()) {
        outputs.push_back(HostTensor{Dtype::F32, entry.shape, {}});
        buffers.output(entry.name).download(outputs.back().data);  // one copy from the device, then to the host
      }
    }
    log_.check();
    return outputs;
  }

  std::unique_ptr<Iterations> open_iterations(const Case&, const Variant& variant,
                                              const std::vector<HostTensor>&) override {
    throw Error(variant.op + " " + variant.variant +
                ": the iteration path (a kernel variant, or any kind under --selftest skip-op) is not implemented in "
                "this runner yet");
  }

 private:
  ValidationLog& log_;
};

}  // namespace
}  // namespace bk::vk

int main(int argc, char** argv) {
  bk::vk::ValidationLog log;  // outlives every device of the command
  bk::vk::VkBackend backend(log);
  const int code = bk::run_runner(
      argc, argv,
      {.backend = "vk", .ops_bit = bk::kVk, .device_timer = "vk_timestamp", .spec = true, .drop_barrier = true},
      backend);
  try {
    log.check();  // every path that opens the device checks this itself; a message that came after it ends here
  } catch (const bk::Error& error) {
    std::cerr << "bk_vk: error: " << error.what() << std::endl;
    return 1;
  }
  return code;
}
