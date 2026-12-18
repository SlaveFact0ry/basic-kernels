#include "busy.h"

#include <algorithm>
#include <chrono>

namespace bk::vk {
namespace {

constexpr ::vk::DeviceSize kBytes = ::vk::DeviceSize{64} << 20;  // each of the two buffers
// The stretch lengths, in copies of kBytes (about 0.15 ms each at the highest state, 0.3 ms at P3).
constexpr int kLeadInCopies = 8;
constexpr int kMinCopies = 1, kMaxCopies = 1024;
constexpr std::chrono::microseconds kOverlong{1000};  // a host wait longer than this shortens the next stretch

}  // namespace

Busy::Busy(const Context& context) : context_(context) {
  if (*context.busy_queue()) submitter_ = std::make_unique<Submitter>(context, context.busy_queue());
}

Busy::~Busy() {
  if (running_) {
    try {
      submitter_->wait(*running_);
    } catch (...) {  // a lost device: nothing runs any more (the Submitter's destructor waits as well)
    }
  }
}

void Busy::start(bool lead_in) {
  if (!submitter_ || running_) return;
  if (!from_) {  // made at the first stretch: a run that times nothing has none of it
    from_.emplace(Buffer::device_local(context_, kBytes));
    to_.emplace(Buffer::device_local(context_, kBytes));
  }
  Cmd& cmd = submitter_->begin();
  const int copies = lead_in ? kLeadInCopies : copies_;
  for (int k = 0; k < copies; ++k) {
    // Each copy after the one before (and after the previous stretch): the same two buffers, one way and back.
    cmd.barrier(::vk::PipelineStageFlagBits::eTransfer,
                ::vk::AccessFlagBits::eTransferRead | ::vk::AccessFlagBits::eTransferWrite,
                ::vk::PipelineStageFlagBits::eTransfer,
                ::vk::AccessFlagBits::eTransferRead | ::vk::AccessFlagBits::eTransferWrite);
    if (k % 2 == 0) {
      cmd.copy(from_->whole(), to_->whole());
    } else {
      cmd.copy(to_->whole(), from_->whole());
    }
  }
  running_ = submitter_->submit(cmd);
  running_lead_in_ = lead_in;
  ++submitted_;
}

void Busy::finish() {
  if (!running_) return;
  const bool early = submitter_->finished(*running_);
  const auto start = std::chrono::steady_clock::now();
  submitter_->wait(*running_);
  running_.reset();
  if (running_lead_in_) return;
  if (early) {
    copies_ = std::min(kMaxCopies, copies_ + copies_ / 2 + 1);
  } else if (std::chrono::steady_clock::now() - start > kOverlong) {
    copies_ = std::max(kMinCopies, copies_ - copies_ / 10 - 1);
  }
}

}  // namespace bk::vk
