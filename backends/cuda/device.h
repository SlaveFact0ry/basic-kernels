// The device side of the CUDA runner: the device of a run, its buffers, and the check of every CUDA call.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bk/case.h"
#include "bk/guard.h"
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
// allocation left; freed when destroyed. The runner's own buffers (the copies of the in-place inputs) are these; the
// buffers the op is handed are GuardedBuffers.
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

 private:
  void* data_ = nullptr;
  size_t bytes_ = 0;
};

// A buffer the op is handed, with guard regions (bk/guard.h) before and after its payload in one allocation:
// kGuardBytes, the payload, kGuardBytes. data() is the payload's address, also for a payload of 0 bytes; it keeps
// cudaMalloc's alignment, since kGuardBytes is a multiple of 256. The payload is zero-filled when allocated and each
// guard filled with word.
class GuardedBuffer {
 public:
  GuardedBuffer(size_t bytes, uint32_t word, std::string role, std::string name);

  void* data() const;
  size_t bytes() const { return bytes_; }

  void upload(const std::vector<std::byte>& host);    // host.size() must be bytes()
  void download(std::vector<std::byte>& host) const;  // host resized to bytes()
  void fill_zero();
  GuardRegions guards() const;  // both guards downloaded

 private:
  DeviceBuffer allocation_;
  size_t bytes_;
  uint32_t word_;
  std::string role_, name_;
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

// The buffers the op of one run can reach, each a GuardedBuffer: one per input and one per output, except that an
// in-place output (CONTEXT §6) is its input's buffer, which starts as the input's values; and the scratch buffers
// that the op creates. The i-th buffer created has the marker guard_word(i): the inputs in the order of
// case_.inputs(), then the outputs that are not in place in the order of case_.expected(), then the scratch buffers.
class RunBuffers {
 public:
  // Allocates every input and output buffer zero-filled and uploads the inputs (in the order of case_.inputs()).
  RunBuffers(const Case& case_, const std::vector<HostTensor>& inputs);

  GuardedBuffer& input(std::string_view name);
  GuardedBuffer& output(std::string_view name);

  // A new scratch buffer of bytes, zero-filled, kept until the run ends.
  GuardedBuffer& add_scratch(std::string_view name, size_t bytes);

  // Every buffer's guards, in the order the buffers were created.
  std::vector<GuardRegions> guards() const;

 private:
  size_t created_ = 0;
  std::vector<std::pair<std::string, GuardedBuffer>> inputs_;
  std::vector<std::pair<std::string, GuardedBuffer>> outputs_;  // the outputs that are not in place
  std::deque<std::pair<std::string, GuardedBuffer>> scratch_;   // a deque: a buffer stays where it is
};

}  // namespace bk::cuda
