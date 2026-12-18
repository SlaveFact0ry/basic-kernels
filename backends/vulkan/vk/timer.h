// The device time of one run of a host file (an iteration): the timestamps around each of its submissions.
//
// Each submission's command buffer starts with a reset of its two queries and a timestamp at the top of the pipe,
// and ends with one at the bottom of the pipe (synchronization 1's vkCmdWriteTimestamp): the second is written once
// every command of the buffer has completed. The run's device time is the sum, over its submissions, of
// ((t1 - t0) & mask) * timestampPeriod nanoseconds, mask keeping the queue family's timestampValidBits. A pair of
// timestamps is compared only within one submission, since Vulkan does not order timestamps across submissions
// without calibration; so the time between submissions (the host's waits, recording, the submission itself) is not
// counted, and two submissions that the device runs at once are counted both, overlap included.
#pragma once

#include <cstdint>

#include "vk/cmd.h"
#include "vk/vulkan.h"

namespace bk::vk {

class Context;

// The time from timestamp t0 to timestamp t1 of one queue in milliseconds: the ticks between them counted modulo
// 2**valid_bits (the queue family's timestampValidBits; the counter wraps around within them, and bits above them are
// not part of the value), times period_ns nanoseconds per tick (timestampPeriod). Correct for an interval shorter
// than the counter's whole range.
double ticks_to_ms(uint64_t t0, uint64_t t1, uint32_t valid_bits, double period_ns);

class Timer {
 public:
  // The query pool's size: the submissions one run may time. One more is an error (exit 1).
  static constexpr uint32_t kSubmissions = 64;

  explicit Timer(const Context& context);

  // A new run: no submission timed yet.
  void restart() { started_ = 0; }

  // The first commands of a submission's command buffer (begin): the reset of its queries and the timestamp
  // before. bk::Error when the run has begun kSubmissions command buffers already.
  void start(Cmd& cmd);

  // The last command of a command buffer that start() began (submit): the timestamp after.
  void stop(Cmd& cmd);

  // The run's device time in milliseconds, once every submission of the run has completed.
  double elapsed_ms() const;

  // The command buffers begun in this run.
  uint32_t started() const { return started_; }

 private:
  ::vk::raii::QueryPool pool_ = nullptr;
  uint32_t started_ = 0;  // command buffers begun in this run; the k-th's queries are 2k and 2k + 1
  uint32_t valid_bits_;
  double period_ns_;
};

}  // namespace bk::vk
