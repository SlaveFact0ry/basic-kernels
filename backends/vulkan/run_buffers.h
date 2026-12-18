// The device of one command of bk_vk, and the buffers of one run on it with the guard regions that every runner
// places around the buffers the op can reach (bk/guard.h).
#pragma once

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
#include "vk/buffer.h"
#include "vk/context.h"
#include "vk/submit.h"

namespace bk::vk {

// The device of one command: the context (instance, device, compute queue), its command buffers and the runner's
// transfers. Destroyed in reverse order, on every path: the staging buffer, the command buffers (each waited for),
// then the device and the instance.
struct Device {
  explicit Device(ValidationLog& log) : context(log), submitter(context), transfers(context, submitter) {}

  Context context;
  Submitter submitter;
  Transfers transfers;
};

// A buffer the op is handed, with guard regions (bk/guard.h) before and after its payload in one VkBuffer:
// kGuardBytes, the payload, kGuardBytes. When created, the payload is zero-filled and each guard filled with word, in
// one command buffer. payload() is the payload's range (offset kGuardBytes, a multiple of
// minStorageBufferOffsetAlignment, which Vulkan bounds by 256): what transfers read and write. binding() is what a
// descriptor binds: from the payload's start to the end of the guard after it, so that a shader indexes from the
// payload's start and an access just past its end lands in that guard.
//
// What the guards catch, and what they do not. bk_vk enables no robustness feature (robustBufferAccess is off,
// `bk_vk info`), so for Vulkan a shader's access outside its descriptor's range is undefined behaviour. This driver
// bounds such accesses anyway: measured with NVIDIA driver 580.196.11, robustBufferAccess off and on, a store
// outside a descriptor's range is dropped and a load returns 0. With the binding above:
// - a load past the payload's end, up to the guard's 4096 elements, reads the NaN marker, so the output is not finite
//   and the comparison fails it; a store there changes the marker, and the check of the guards after the launch ends
//   the run with exit 1 (the common core's message);
// - an access before the payload's start, beyond the guard after it, or whose index wraps around, falls outside the
//   descriptor's range: on this driver a store is dropped and a load reads 0, which no guard sees (a load of 0 may
//   still fail the comparison); by the specification it is undefined. Not caught on any driver, as on CUDA: a write
//   of the marker's own bits, a write into an input's payload;
// - a transfer of the runner or of a host file (Cmd::fill, Cmd::copy, a raw command) that reaches past the payload,
//   before or after it, changes a guard and is caught.
// A shader's runtime array therefore has length() = the tensor's elements + 4096: an element count must come from
// push constants (as op00_saxpy's n does), never from length().
class GuardedBuffer {
 public:
  GuardedBuffer(Device& device, size_t bytes, uint32_t word, std::string role, std::string name);

  BufferRange payload() const { return buffer_.range(kGuardBytes, bytes_); }
  BufferRange binding() const { return buffer_.range(kGuardBytes, bytes_ + kGuardBytes); }
  size_t bytes() const { return bytes_; }

  void upload(const std::vector<std::byte>& host);    // host.size() must be bytes()
  void download(std::vector<std::byte>& host) const;  // host resized to bytes()
  void fill_zero();
  GuardRegions guards() const;  // both guards downloaded

 private:
  Device& device_;
  Buffer buffer_;
  size_t bytes_;
  uint32_t word_;
  std::string role_, name_;
};

// The buffers the op of one run can reach, each a GuardedBuffer: one per input and one per output, except that an
// in-place output (CONTEXT §6) is its input's buffer, which starts as the input's values; and the scratch buffers
// that the op creates. The i-th buffer created has the marker guard_word(i): the inputs in the order of
// case_.inputs(), then the outputs that are not in place in the order of case_.expected(), then the scratch buffers.
class RunBuffers {
 public:
  // Allocates every input and output buffer zero-filled and uploads the inputs (in the order of case_.inputs()).
  RunBuffers(Device& device, const Case& case_, const std::vector<HostTensor>& inputs);

  GuardedBuffer& input(std::string_view name);
  GuardedBuffer& output(std::string_view name);

  // A new scratch buffer of bytes, zero-filled, kept until the run ends.
  GuardedBuffer& add_scratch(std::string_view name, size_t bytes);

  // Every buffer's guards, in the order the buffers were created.
  std::vector<GuardRegions> guards() const;

 private:
  Device& device_;
  size_t created_ = 0;
  std::vector<std::pair<std::string, GuardedBuffer>> inputs_;
  std::vector<std::pair<std::string, GuardedBuffer>> outputs_;  // the outputs that are not in place
  std::deque<std::pair<std::string, GuardedBuffer>> scratch_;   // a deque: a buffer stays where it is
};

}  // namespace bk::vk
