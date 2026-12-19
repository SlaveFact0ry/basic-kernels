// bk_cuda, the CUDA runner (CONTEXT §7). The shared driver (common/) implements the command line, the registry, the
// case files, the iteration rules and the exit codes; this file is the CUDA backend. The per-op host files (host/)
// and kernels (kernels/) are sources of this executable as well (backends/cuda/CMakeLists.txt).
#include <array>
#include <cstring>
#include <memory>

#include "bk/driver.h"
#include "bk/error.h"
#include "bk/registry.h"
#include "device.h"
#include "op.h"

namespace bk::cuda {
namespace {

// The stream of the iteration path: the default stream (op.h, OpCtx::stream).
constexpr cudaStream_t kStream = 0;

// "13.0" for 13000: cudaDriverGetVersion and cudaRuntimeGetVersion give 1000 * major + 10 * minor.
std::string version_text(int version) {
  return std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
}

// The tensor named name in tensors (a vector of Tensor, const or not); an Error naming the ones there otherwise.
// role: "input" or "output", for the message.
template <typename Tensors>
auto& find_tensor(Tensors& tensors, std::string_view name, const char* role) {
  std::string names;
  for (auto& tensor : tensors) {
    if (tensor.name() == name) return tensor;
    names += (names.empty() ? "" : ", ") + quote(tensor.name());
  }
  throw Error("the case has no " + std::string(role) + " " + quote(name) + " (its " + role + "s: " + names + ")");
}

// The OpCtx of one run: the case's tensors on the device, its params, and the scratch buffers of alloc (each one of
// the run's guarded buffers, RunBuffers). Its errors get the variant's name from CudaIterations, which calls the host
// functions.
class Context final : public OpCtx {
 public:
  Context(const Case& case_, RunBuffers& buffers) : case_(case_), buffers_(buffers) {
    for (const InputEntry& entry : case_.inputs()) {
      inputs_.emplace_back(entry.name, entry.dtype, entry.shape, buffers.input(entry.name).data());
    }
    for (const ExpectedEntry& entry : case_.expected()) {
      outputs_.emplace_back(entry.name, Dtype::F32, entry.shape, buffers.output(entry.name).data());
    }
  }

  const Tensor& in(std::string_view name) const override { return find_tensor(inputs_, name, "input"); }
  Tensor& out(std::string_view name) override { return find_tensor(outputs_, name, "output"); }
  float param_f32(std::string_view name) const override { return case_.param_f32(name); }
  int64_t param_i64(std::string_view name) const override { return case_.param_i64(name); }

  void* alloc(std::string_view name, size_t bytes) override {
    for (const auto& [scratch, buffer] : scratch_) {
      if (scratch != name) continue;
      if (buffer->bytes() != bytes) {
        throw Error("alloc " + quote(name) + " of " + std::to_string(bytes) + " bytes, created with " +
                    std::to_string(buffer->bytes()));
      }
      return buffer->data();
    }
    if (!preparing) {
      throw Error("alloc " + quote(name) +
                  " outside prepare: scratch buffers are created in prepare, outside the timer");
    }
    scratch_.emplace_back(std::string(name), &buffers_.add_scratch(name, bytes));
    return scratch_.back().second->data();
  }

  bool preparing = false;  // set while the host file's prepare runs

 private:
  const Case& case_;
  RunBuffers& buffers_;
  std::vector<Tensor> inputs_;   // in the order of case_.inputs()
  std::vector<Tensor> outputs_;  // in the order of case_.expected()
  // The scratch buffers by name, each owned by buffers_.
  std::vector<std::pair<std::string, GuardedBuffer*>> scratch_;
};

// The UUID of device 0, the device of the command (Device), as NVML knows it (bk/power_state.h).
DeviceUuid cuda_uuid() {
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  DeviceUuid uuid{};
  std::memcpy(uuid.data(), properties.uuid.bytes, uuid.size());
  return uuid;
}

// The iteration path of bk_cuda (bk::Iterations): restore and poison with asynchronous copies and fills on the
// default stream, then a stream synchronisation, all outside the timer; the op body between two events recorded
// on the same stream, then cudaGetLastError for the launch and cudaEventSynchronize for its completion; the guards
// and the outputs (and once, at the end, the inputs) downloaded with cudaMemcpy, after that synchronisation and
// outside the timer. Every error of prepare and of the op body (the host function's own, its OpCtx's, its launch's)
// starts with "<op> <variant>: ".
class CudaIterations final : public Iterations {
 public:
  CudaIterations(const Case& case_, const Variant& variant, const std::vector<HostTensor>& inputs)
      : case_(case_),
        buffers_(case_, inputs),
        context_(case_, buffers_),
        what_(variant.op + " " + variant.variant),
        entry_(variant.kind == Kind::Kernel ? &static_cast<const Registration*>(variant.registration)->entry
                                            : nullptr) {
    for (const ExpectedEntry& entry : case_.expected()) {
      GuardedBuffer& output = buffers_.output(entry.name);
      if (!case_.in_place(entry.name)) {
        poisoned_.push_back(&output);
        continue;
      }
      // The device copy of an in-place tensor's input, from which reset restores it.
      for (size_t i = 0; i < case_.inputs().size(); ++i) {
        if (case_.inputs()[i].name != entry.name) continue;
        restored_.push_back({&output, DeviceBuffer(output.bytes())});
        restored_.back().input.upload(inputs[i].data);
      }
    }
  }

  Status prepare() override {
    if (entry_ == nullptr || entry_->prepare == nullptr) return Status::Ok;
    return named([this] {
      context_.preparing = true;
      const Status status = entry_->prepare(context_);
      context_.preparing = false;
      if (status == Status::NotImplemented) return status;
      check(cudaGetLastError(), "a launch in prepare (cudaGetLastError)");
      check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after prepare");
      return status;
    });
  }

  void reset() override {
    for (const Restore& restore : restored_) {
      if (restore.input.bytes() == 0) continue;
      check(cudaMemcpyAsync(restore.tensor->data(), restore.input.data(), restore.input.bytes(),
                            cudaMemcpyDeviceToDevice, kStream),
            "cudaMemcpyAsync (restore of an in-place tensor)");
    }
    for (GuardedBuffer* output : poisoned_) {
      if (output->bytes() == 0) continue;
      check(cudaMemsetAsync(output->data(), 0xFF, output->bytes(), kStream), "cudaMemsetAsync (poison of an output)");
    }
    check(cudaStreamSynchronize(kStream), "cudaStreamSynchronize after the restore and the poison");
  }

  Status body() override {
    if (entry_ == nullptr) throw Error("the iteration path has no op body to run for a variant of this kind");
    return named([this] {
      check(cudaEventRecord(start_.get(), kStream), "cudaEventRecord (start)");
      const Status status = entry_->launch(context_);
      if (status == Status::NotImplemented) return status;
      check(cudaGetLastError(), "the launch (cudaGetLastError)");
      check(cudaEventRecord(stop_.get(), kStream), "cudaEventRecord (stop)");
      check(cudaEventSynchronize(stop_.get()), "the op on the device (cudaEventSynchronize)");
      return status;
    });
  }

  double device_ms() override {
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start_.get(), stop_.get()), "cudaEventElapsedTime");
    return ms;
  }

  std::vector<GuardRegions> guards() override { return buffers_.guards(); }

  void download(size_t index, std::vector<std::byte>& bytes) override {
    buffers_.output(case_.expected().at(index).name).download(bytes);
  }

  void download_input(size_t index, std::vector<std::byte>& bytes) override {
    buffers_.input(case_.inputs().at(index).name).download(bytes);
  }

  std::optional<DeviceUuid> device_uuid() override { return cuda_uuid(); }

 private:
  // run(), with an Error it throws prefixed by "<op> <variant>: ".
  template <typename Run>
  Status named(Run run) {
    try {
      return run();
    } catch (const Error& error) {
      throw Error(what_ + ": " + error.what());
    }
  }

  struct Restore {
    GuardedBuffer* tensor;  // the in-place tensor's buffer
    DeviceBuffer input;     // a copy of its input
  };

  // The members are destroyed in reverse order: everything is freed before the device is closed.
  const Device device_;
  const Case& case_;
  RunBuffers buffers_;
  std::vector<Restore> restored_;
  std::vector<GuardedBuffer*> poisoned_;  // the outputs that are not in place
  Event start_, stop_;
  Context context_;
  std::string what_;    // "<op> <variant>", for the messages
  const Entry* entry_;  // the kernel's host functions; nullptr for a kind without an op body
};

class CudaBackend final : public Backend {
 public:
  void info(std::ostream& out) override {
    const Device device;
    int count = 0, driver = 0, runtime = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    std::array<char, 32> bus_id{};
    check(cudaDeviceGetPCIBusId(bus_id.data(), static_cast<int>(bus_id.size()), 0), "cudaDeviceGetPCIBusId");
    out << "device_index: 0\n"
        << "device_count: " << count << "\n"
        << "device_name: " << properties.name << "\n"
        << "compute_capability: " << properties.major << "." << properties.minor
        << "\n"
        // CUDA versions: the newest the driver supports, and the runtime's. Not nvidia-smi's driver version, which
        // is the driver's release number.
        << "cuda_driver_version: " << version_text(driver) << "\n"
        << "cuda_runtime_version: " << version_text(runtime) << "\n"
        << "pci_bus_id: " << bus_id.data() << "\n"
        << "multiprocessor_count: " << properties.multiProcessorCount << "\n"
        << "warp_size: " << properties.warpSize << "\n"
        << "max_threads_per_block: " << properties.maxThreadsPerBlock << "\n"
        << "max_threads_per_multiprocessor: " << properties.maxThreadsPerMultiProcessor << "\n"
        << "registers_per_block: " << properties.regsPerBlock << "\n"
        << "registers_per_multiprocessor: " << properties.regsPerMultiprocessor << "\n"
        << "shared_memory_per_block_bytes: " << properties.sharedMemPerBlock << "\n"
        << "shared_memory_per_block_optin_bytes: " << properties.sharedMemPerBlockOptin << "\n"
        << "shared_memory_per_multiprocessor_bytes: " << properties.sharedMemPerMultiprocessor << "\n"
        << "l2_cache_bytes: " << properties.l2CacheSize << "\n"
        << "memory_bus_width_bits: " << properties.memoryBusWidth << "\n"
        << "total_global_memory_bytes: " << properties.totalGlobalMem << "\n";
    print_power_info(out, cuda_uuid());
  }

  std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                     const std::vector<HostTensor>& expected, const RunArgs&) override {
    const Device device;  // declared first: closed after the buffers are freed
    RunBuffers buffers(case_, inputs);
    for (size_t i = 0; i < case_.expected().size(); ++i) {
      GuardedBuffer& output = buffers.output(case_.expected()[i].name);
      if (kind == Kind::Passthrough) {
        output.upload(expected[i].data);
      } else {
        output.fill_zero();  // an in-place output holds its input until now
      }
    }
    std::vector<HostTensor> outputs;
    for (const ExpectedEntry& entry : case_.expected()) {
      outputs.push_back(HostTensor{Dtype::F32, entry.shape, {}});
      buffers.output(entry.name).download(outputs.back().data);
    }
    return outputs;
  }

  std::unique_ptr<Iterations> open_iterations(const Case& case_, const Variant& variant,
                                              const std::vector<HostTensor>& inputs, const RunArgs&) override {
    return std::make_unique<CudaIterations>(case_, variant, inputs);
  }
};

}  // namespace
}  // namespace bk::cuda

int main(int argc, char** argv) {
  bk::cuda::CudaBackend backend;
  return bk::run_runner(
      argc, argv, {.backend = "cuda", .ops_bit = bk::kCuda, .device_timer = "cudaEvent", .measure = true}, backend);
}
