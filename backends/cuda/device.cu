#include "bk/error.h"
#include "device.h"

namespace bk::cuda {

void check(cudaError_t result, const char* call) {
  if (result != cudaSuccess) {
    throw Error(std::string(call) + " failed: " + cudaGetErrorName(result) + " (" + cudaGetErrorString(result) + ")");
  }
}

Device::Device() {
  int count = 0;
  check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  check(cudaSetDevice(0), "cudaSetDevice");
}

// The explicit close of this process's use of the device. cuda_runtime_api.h: cudaDeviceReset "Destroy[s] all
// allocations and reset[s] all state on the current device in the current process". It ends this process's
// context only; it is not a reset of the card (as nvidia-smi --gpu-reset is), which other processes would notice
// and which the repository's rules forbid.
Device::~Device() { cudaDeviceReset(); }

DeviceBuffer::DeviceBuffer(size_t bytes) : bytes_(bytes) {
  if (bytes_ == 0) return;  // an empty tensor has no buffer
  check(cudaMalloc(&data_, bytes_), "cudaMalloc");
  try {
    fill_zero();
  } catch (...) {
    cudaFree(data_);
    throw;
  }
}

DeviceBuffer::~DeviceBuffer() {
  if (data_ != nullptr) cudaFree(data_);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

void DeviceBuffer::upload(const std::vector<std::byte>& host) {
  if (host.size() != bytes_)
    throw Error("upload of " + std::to_string(host.size()) + " bytes to a buffer of " + std::to_string(bytes_));
  if (bytes_ > 0) check(cudaMemcpy(data_, host.data(), bytes_, cudaMemcpyHostToDevice), "cudaMemcpy to the device");
}

std::vector<std::byte> DeviceBuffer::download() const {
  std::vector<std::byte> host(bytes_);
  if (bytes_ > 0) check(cudaMemcpy(host.data(), data_, bytes_, cudaMemcpyDeviceToHost), "cudaMemcpy to the host");
  return host;
}

void DeviceBuffer::fill_zero() {
  if (bytes_ > 0) check(cudaMemset(data_, 0, bytes_), "cudaMemset");
}

Event::Event() { check(cudaEventCreate(&event_), "cudaEventCreate"); }

Event::~Event() { cudaEventDestroy(event_); }

RunBuffers::RunBuffers(const Case& case_, const std::vector<HostTensor>& inputs) {
  inputs_.reserve(case_.inputs().size());
  for (size_t i = 0; i < case_.inputs().size(); ++i) {
    inputs_.emplace_back(case_.inputs()[i].name, DeviceBuffer(inputs[i].data.size()));
    inputs_.back().second.upload(inputs[i].data);
  }
  outputs_.reserve(case_.expected().size());
  for (const ExpectedEntry& entry : case_.expected()) {
    if (case_.in_place(entry.name)) continue;
    outputs_.emplace_back(entry.name, DeviceBuffer(static_cast<size_t>(element_count(entry.shape)) * kElementBytes));
  }
}

DeviceBuffer& RunBuffers::input(std::string_view name) {
  for (auto& [tensor, buffer] : inputs_) {
    if (tensor == name) return buffer;
  }
  throw Error("no input " + quote(name));
}

DeviceBuffer& RunBuffers::output(std::string_view name) {
  for (auto& [tensor, buffer] : outputs_) {
    if (tensor == name) return buffer;
  }
  return input(name);  // in place
}

}  // namespace bk::cuda
