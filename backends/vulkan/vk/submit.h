// The command buffers of bk_vk's compute queue: begin, submit and wait, called in any order and as often as a per-op
// host file or the runner asks, each submission with a fence of its own.
//
// Derived from Cross-Platform-AI (https://github.com/Pseudo-Lab/Cross-Platform-AI), commit
// 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051, MIT License (THIRD_PARTY_NOTICES.md): createCommandPool,
// allocateCommandBuffer, createFence and submitAndWait of examples/13-multiple-dispatches/main.cpp (begin, record,
// submit, wait for the fence). Modifications: a command buffer and a fence per submission, the command buffer
// allocated at begin and freed once waited for, the fence taken at submit from those waited for before (or created)
// and kept, instead of one of each recorded once and resubmitted; begin, submit and wait are separate calls, and the
// submissions not yet waited for are counted; the wait polls the fence before it blocks; a failed fence wait is an
// exception (the original waits for the device to be idle and returns false).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <utility>
#include <vector>

#include "vk/cmd.h"
#include "vk/vulkan.h"

namespace bk::vk {

class Context;

// A submission of Submitter::submit, until Submitter::wait has waited for it.
struct Submission {
  uint64_t id = 0;
};

class Submitter {
 public:
  // Submits to queue, the context's compute queue unless another of its queues is given (busy.h).
  explicit Submitter(const Context& context);
  Submitter(const Context& context, const ::vk::raii::Queue& queue);

  // Waits for every submission that was not waited for, so that no command buffer or buffer of the caller is freed
  // while the device still runs it.
  ~Submitter();

  Submitter(const Submitter&) = delete;
  Submitter& operator=(const Submitter&) = delete;

  // A new primary command buffer, recording, for one submission (one-time submit). The reference stays valid until
  // the submission is waited for.
  Cmd& begin();

  // Ends the recording of cmd, begun by begin(), and submits it to the queue with a fence of its own.
  Submission submit(Cmd& cmd);

  // Waits until the device has finished the submission, then frees its command buffer and keeps its fence for a later
  // submission. The fence is polled for up to kPoll (500 us), then waited for blocking. A submission that was already
  // waited for, or that is not this Submitter's, is a bk::Error.
  void wait(Submission submission);

  // Whether the device has finished the submission (its fence is signalled), without waiting; true for a submission
  // already waited for.
  bool finished(Submission submission) const;

  // The command buffers begun and not submitted, and the submissions not waited for.
  size_t recording() const;
  size_t submitted() const;

  // begin(), record(cmd), submit() and wait(): a command buffer of the runner's own. If record throws, the command
  // buffer is discarded unsubmitted.
  template <typename Record>
  void run(Record&& record) {
    Cmd& cmd = begin();
    try {
      std::forward<Record>(record)(cmd);
    } catch (...) {
      discard(cmd);
      throw;
    }
    wait(submit(cmd));
  }

 private:
  struct Entry {
    uint64_t id;
    Cmd cmd;
    ::vk::raii::Fence fence = nullptr;  // created by submit
  };

  Entry& entry_of(const Cmd& cmd);
  void discard(const Cmd& cmd);  // an entry that was not submitted

  // Long enough for a short submission to be seen within microseconds (saxpy on 4 Mi elements takes 0.12 ms), short
  // enough that a long one does not keep a core busy: after it, the wait blocks.
  static constexpr std::chrono::microseconds kPoll{500};

  const Context& context_;
  const ::vk::raii::Queue& queue_;
  ::vk::raii::CommandPool pool_ = nullptr;
  std::vector<::vk::raii::Fence> free_fences_;  // signalled once, waited for, not yet reset
  std::list<Entry> entries_;                    // a list: an entry stays where it is while others come and go
  uint64_t next_id_ = 1;
};

}  // namespace bk::vk
