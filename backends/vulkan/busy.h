// The work bk_vk keeps the card busy with in measurement mode (--measure, common/include/bk/driver.h): between the
// launches of a timed run and in the lead-in before the first, outside the timed interval, so that the card stays in
// the state it measures in (common/include/bk/power_state.h). Without --measure none of it is submitted. Measured with
// driver 580.196.11: under bk_vk's own pattern (a short submission, then several milliseconds of downloads and
// comparisons on the host) the card sits at P3 (memory clock 5001 of 9751 MHz) and a memory-bound kernel takes about
// 1.9 times as long as at the state a CUDA process sits in; with the gaps covered by this work the memory clock reaches
// 9501 to 9751 MHz after a lead-in of 3 to 5 s (driver.h) and stays there. The memory clock (not the SM clock:
// bk/power_state.h) is what it raises. Buffer fills on the op's own queue and an ALU spin did not raise it; copies on a
// second queue do, a compute shader's or vkCmdCopyBuffer's alike (measured), and the latter needs no shader.
//
// The work: vkCmdCopyBuffer between two private buffers of 64 MiB, one way and back, on the second queue of the
// compute queue's family, so that it runs while the host downloads and compares on the first. Its buffers are the
// runner's own, in no descriptor set of the op and in no guard or comparison. A stretch starts after a launch
// (start) and is waited for before the next reset (finish): the host does not submit the reset nor the op body
// until the device has finished it, so nothing of it runs during the timed interval or overlaps a command buffer of
// the op on the device.
#pragma once

#include <memory>
#include <optional>

#include "vk/buffer.h"
#include "vk/context.h"
#include "vk/submit.h"

namespace bk::vk {

// Made by bk_vk's runner at the first stretch (runner.cpp, start_busy), which the driver asks for only in measurement
// mode: a run without --measure has no Busy, no submitter on the second queue and no buffers of it.
class Busy {
 public:
  explicit Busy(const Context& context);
  ~Busy();
  Busy(const Busy&) = delete;
  Busy& operator=(const Busy&) = delete;

  // Whether there is a second queue to work on: false when the family has one queue (`bk_vk info`'s
  // compute_queue_count; timing.json's lead_in then says "unavailable").
  bool available() const { return submitter_ != nullptr; }

  // Submits a stretch of copies, not waited for: lead_in, a short fixed one (the lead-in repeats it); otherwise one
  // whose length follows the gap it covers: longer when the previous stretch had finished before the host came back,
  // shorter when the host waited more than 1 ms for it.
  void start(bool lead_in);

  // Returns once the stretch started last has finished on the device; nothing when none runs.
  void finish();

  bool running() const { return running_.has_value(); }

  // The stretches submitted so far.
  int submitted() const { return submitted_; }

 private:
  const Context& context_;
  std::unique_ptr<Submitter> submitter_;  // on the second queue
  std::optional<Buffer> from_, to_;
  std::optional<Submission> running_;
  int submitted_ = 0;
  bool running_lead_in_ = false;
  int copies_ = 32;  // in a stretch between launches
};

}  // namespace bk::vk
