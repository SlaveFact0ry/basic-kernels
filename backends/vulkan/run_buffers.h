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
// kGuardBytes, the payload, kGuardBytes. payload() is the payload's range (offset kGuardBytes, a multiple of
// minStorageBufferOffsetAlignment, which Vulkan bounds by 256), from whose start a shader indexes through a
// storage-buffer descriptor of that range. When created, the payload is zero-filled and each guard filled with word,
// in one command buffer.
//
// What the guards can catch. bk_vk enables no robustness feature (robustBufferAccess is off, `bk_vk info`), so for
// Vulkan a shader's access outside its descriptor's range is undefined behaviour; with robustBufferAccess on, Vulkan
// would bound it by the range (a load returns 0 or some value of the buffer's memory, a store is dropped or lands
// somewhere in that memory). This driver bounds such accesses either way. Measured on the RTX 3090 with driver 580,
// with the feature off and on, a descriptor of a payload of 1024 elements, device-local memory: a store one element,
// 100 elements or past the guard outside the range, after its end or before its start, is dropped, and such a load
// returns 0. So the guards see nothing of what a shader does through a descriptor of the payload's range: an
// out-of-range store leaves every buffer as it was, and an out-of-range load reads 0, not the NaN marker, which only
// the comparison of the outputs can notice. What they catch is a transfer, of the runner or of a host file
// (Cmd::fill, Cmd::copy, a raw command), that reaches past the payload; and on a driver that does not bound a
// shader's accesses, one just outside the range lands in a guard, as on CUDA. Not caught on any driver, as on CUDA:
// an access farther than the guard, a write of the marker's own bits, a write into an input's payload.
class GuardedBuffer {
 public:
  GuardedBuffer(Device& device, size_t bytes, uint32_t word, std::string role, std::string name);

  BufferRange payload() const { return buffer_.range(kGuardBytes, bytes_); }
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
