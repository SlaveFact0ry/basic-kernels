// The work bk_vk keeps the card busy with between the launches of a timed run, outside the timed interval, so that the
// card stays in the state it measures in (common/include/bk/power_state.h). Measured with driver 580.196.11: under
// bk_vk's own pattern (a short submission, then several milliseconds of downloads and comparisons on the host) the
// card sits at P3 (memory clock 5001 of 9751 MHz) and a memory-bound kernel takes about 1.9 times as long as at the
// state a CUDA process sits in; with the gaps covered by this work the memory clock reaches 9501 to 9751 MHz after a
// lead-in of 3 to 4 s (driver.h) and stays there. A load of buffer fills (vkCmdFillBuffer) or of an ALU spin did not
// raise it; a memory-bound compute shader did.
//
// The work: copies of one private buffer into another (glsl/busy_copy.comp, 64 MiB each) on the second queue of the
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
#include "vk/pipeline.h"
#include "vk/submit.h"

namespace bk::vk {

class Busy {
 public:
  explicit Busy(const Context& context);
  ~Busy();
  Busy(const Busy&) = delete;
  Busy& operator=(const Busy&) = delete;

  // Whether there is a second queue to work on: false when the family has one queue (the card then keeps its own
  // state, and the run says so in "comparable").
  bool available() const { return submitter_ != nullptr; }

  // Submits a stretch of copies, not waited for: lead_in, a short fixed one (the lead-in repeats it); otherwise one
  // whose length follows the gap it covers: longer when the previous stretch had finished before the host came back,
  // shorter when the host waited more than 1 ms for it.
  void start(bool lead_in);

  // Returns once the stretch started last has finished on the device; nothing when none runs.
  void finish();

  bool running() const { return running_.has_value(); }

 private:
  const Context& context_;
  std::unique_ptr<Submitter> submitter_;  // on the second queue
  SpecOverrides overrides_{{}};           // none: --spec is the op's
  std::optional<Buffer> from_, to_;
  std::unique_ptr<Pipeline> pipeline_;
  std::unique_ptr<DescriptorSet> set_;
  std::optional<Submission> running_;
  bool running_lead_in_ = false;
  int copies_ = 32;  // in a stretch between launches
};

}  // namespace bk::vk
