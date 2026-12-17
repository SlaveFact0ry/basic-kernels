// The device side of the CUDA runner: the device of a run, its buffers, and the check of every CUDA call.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bk/case.h"
#include "bk/tensor.h"

namespace bk::cuda {

// Throws bk::Error naming the call and the CUDA error unless result is cudaSuccess.
void check(cudaError_t result, const char* call);

// The device of one command: device 0 of those CUDA_VISIBLE_DEVICES leaves, selected when constructed and closed
// when destroyed, on every path: cudaDeviceReset frees what this process still has allocated and ends its context
// (device.cu).
class Device {
 public:
  Device();
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

// A device buffer, zero-filled when allocated, so that a byte nothing writes reads 0 and not what an earlier
// allocation left; freed when destroyed.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(DeviceBuffer&&) = delete;

  void* data() const { return data_; }
  size_t bytes() const { return bytes_; }

  void upload(const std::vector<std::byte>& host);  // host.size() must be bytes()
  std::vector<std::byte> download() const;
  void fill_zero();

 private:
  void* data_ = nullptr;
  size_t bytes_ = 0;
};

// A CUDA event that records time (cudaEventCreate's default flags), destroyed with the object.
class Event {
 public:
  Event();
  ~Event();
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

// The buffers of one run: one per input and one per output, except that an in-place output (CONTEXT §6) is its
// input's buffer, which starts as the input's values.
class RunBuffers {
 public:
  // Allocates every buffer zero-filled and uploads the inputs (in the order of case_.inputs()).
  RunBuffers(const Case& case_, const std::vector<HostTensor>& inputs);

  DeviceBuffer& input(std::string_view name);
  DeviceBuffer& output(std::string_view name);

 private:
  std::vector<std::pair<std::string, DeviceBuffer>> inputs_;
  std::vector<std::pair<std::string, DeviceBuffer>> outputs_;  // the outputs that are not in place
};

}  // namespace bk::cuda
