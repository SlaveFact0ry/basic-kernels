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
  if (const cudaError_t result = cudaMemset(data_, 0, bytes_); result != cudaSuccess) {
    cudaFree(data_);
    check(result, "cudaMemset");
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

static_assert(kGuardBytes % 256 == 0, "the payload after a guard keeps the 256-byte alignment of cudaMalloc");

GuardedBuffer::GuardedBuffer(size_t bytes, uint32_t word, std::string role, std::string name)
    : allocation_(kGuardBytes + bytes + kGuardBytes),
      bytes_(bytes),
      word_(word),
      role_(std::move(role)),
      name_(std::move(name)) {
  const std::vector<std::byte> guard = guard_region(word_);
  auto* const start = static_cast<std::byte*>(allocation_.data());
  check(cudaMemcpy(start, guard.data(), kGuardBytes, cudaMemcpyHostToDevice), "cudaMemcpy of a guard");
  check(cudaMemcpy(start + kGuardBytes + bytes_, guard.data(), kGuardBytes, cudaMemcpyHostToDevice),
        "cudaMemcpy of a guard");
}

void* GuardedBuffer::data() const { return static_cast<std::byte*>(allocation_.data()) + kGuardBytes; }

void GuardedBuffer::upload(const std::vector<std::byte>& host) {
  if (host.size() != bytes_)
    throw Error("upload of " + std::to_string(host.size()) + " bytes to a buffer of " + std::to_string(bytes_));
  if (bytes_ > 0) check(cudaMemcpy(data(), host.data(), bytes_, cudaMemcpyHostToDevice), "cudaMemcpy to the device");
}

void GuardedBuffer::download(std::vector<std::byte>& host) const {
  host.resize(bytes_);
  if (bytes_ > 0) check(cudaMemcpy(host.data(), data(), bytes_, cudaMemcpyDeviceToHost), "cudaMemcpy to the host");
}

void GuardedBuffer::fill_zero() {
  if (bytes_ > 0) check(cudaMemset(data(), 0, bytes_), "cudaMemset");
}

GuardRegions GuardedBuffer::guards() const {
  GuardRegions regions{.role = role_,
                       .name = name_,
                       .elements = static_cast<int64_t>(bytes_ / kElementBytes),
                       .word = word_,
                       .before = std::vector<std::byte>(kGuardBytes),
                       .after = std::vector<std::byte>(kGuardBytes)};
  const auto* const start = static_cast<const std::byte*>(allocation_.data());
  check(cudaMemcpy(regions.before.data(), start, kGuardBytes, cudaMemcpyDeviceToHost), "cudaMemcpy of a guard");
  check(cudaMemcpy(regions.after.data(), start + kGuardBytes + bytes_, kGuardBytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy of a guard");
  return regions;
}

Event::Event() { check(cudaEventCreate(&event_), "cudaEventCreate"); }

Event::~Event() { cudaEventDestroy(event_); }

RunBuffers::RunBuffers(const Case& case_, const std::vector<HostTensor>& inputs) {
  inputs_.reserve(case_.inputs().size());
  for (size_t i = 0; i < case_.inputs().size(); ++i) {
    const std::string& name = case_.inputs()[i].name;
    inputs_.emplace_back(name, GuardedBuffer(inputs[i].data.size(), guard_word(created_++),
                                             case_.in_place(name) ? "in-place tensor" : "input", name));
    inputs_.back().second.upload(inputs[i].data);
  }
  outputs_.reserve(case_.expected().size());
  for (const ExpectedEntry& entry : case_.expected()) {
    if (case_.in_place(entry.name)) continue;
    outputs_.emplace_back(entry.name, GuardedBuffer(static_cast<size_t>(element_count(entry.shape)) * kElementBytes,
                                                    guard_word(created_++), "output", entry.name));
  }
}

GuardedBuffer& RunBuffers::input(std::string_view name) {
  for (auto& [tensor, buffer] : inputs_) {
    if (tensor == name) return buffer;
  }
  throw Error("no input " + quote(name));
}

GuardedBuffer& RunBuffers::output(std::string_view name) {
  for (auto& [tensor, buffer] : outputs_) {
    if (tensor == name) return buffer;
  }
  return input(name);  // in place
}

GuardedBuffer& RunBuffers::add_scratch(std::string_view name, size_t bytes) {
  scratch_.emplace_back(std::string(name),
                        GuardedBuffer(bytes, guard_word(created_++), "scratch buffer", std::string(name)));
  return scratch_.back().second;
}

std::vector<GuardRegions> RunBuffers::guards() const {
  std::vector<GuardRegions> regions;
  for (const auto* buffers : {&inputs_, &outputs_}) {
    for (const auto& [name, buffer] : *buffers) regions.push_back(buffer.guards());
  }
  for (const auto& [name, buffer] : scratch_) regions.push_back(buffer.guards());
  return regions;
}

}  // namespace bk::cuda
