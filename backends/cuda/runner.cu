// bk_cuda, the CUDA runner (CONTEXT §7). The shared driver (common/) implements the command line, the registry, the
// case files and the exit codes; this file is the CUDA backend. The per-op host files (host/) and kernels
// (kernels/) are sources of this executable as well (backends/cuda/CMakeLists.txt).
#include <array>

#include "bk/driver.h"
#include "bk/registry.h"
#include "device.h"

namespace bk::cuda {
namespace {

// "13.0" for 13000: cudaDriverGetVersion and cudaRuntimeGetVersion give 1000 * major + 10 * minor.
std::string version_text(int version) {
  return std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
}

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
  }

  std::vector<HostTensor> run_direct(const Case& case_, Kind kind, const std::vector<HostTensor>& inputs,
                                     const std::vector<HostTensor>& expected) override {
    const Device device;  // declared first: closed after the buffers are freed
    RunBuffers buffers(case_, inputs);
    for (size_t i = 0; i < case_.expected().size(); ++i) {
      DeviceBuffer& output = buffers.output(case_.expected()[i].name);
      if (kind == Kind::Passthrough) {
        output.upload(expected[i].data);
      } else {
        output.fill_zero();  // an in-place output holds its input until now
      }
    }
    std::vector<HostTensor> outputs;
    for (const ExpectedEntry& entry : case_.expected()) {
      outputs.push_back(HostTensor{Dtype::F32, entry.shape, buffers.output(entry.name).download()});
    }
    return outputs;
  }
};

}  // namespace
}  // namespace bk::cuda

int main(int argc, char** argv) {
  bk::cuda::CudaBackend backend;
  return bk::run_runner(argc, argv, {.backend = "cuda", .ops_bit = bk::kCuda}, backend);
}
