// Derived from Cross-Platform-AI, commit 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051 (MIT License): source, scope and
// modifications in submit.h.
#include "vk/submit.h"

#include <chrono>
#include <string>

#include "bk/error.h"
#include "vk/context.h"

namespace bk::vk {

Submitter::Submitter(const Context& context) : Submitter(context, context.queue()) {}

Submitter::Submitter(const Context& context, const ::vk::raii::Queue& queue) : context_(context), queue_(queue) {
  ::vk::CommandPoolCreateInfo info{};
  info.queueFamilyIndex = context.queue_family();
  pool_ = ::vk::raii::CommandPool(context.device(), info);
}

Submitter::~Submitter() {
  for (Entry& entry : entries_) {
    if (!*entry.fence) continue;
    try {
      (void)context_.device().waitForFences(*entry.fence, VK_TRUE, UINT64_MAX);
    } catch (...) {  // a lost device: nothing runs any more
    }
  }
}

Cmd& Submitter::begin() {
  ::vk::CommandBufferAllocateInfo allocation{};
  allocation.commandPool = *pool_;
  allocation.level = ::vk::CommandBufferLevel::ePrimary;
  allocation.commandBufferCount = 1;
  ::vk::raii::CommandBuffers buffers(context_.device(), allocation);
  ::vk::CommandBufferBeginInfo info{};
  info.flags = ::vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
  buffers.front().begin(info);
  entries_.push_back(Entry{next_id_++, Cmd(std::move(buffers.front()))});
  return entries_.back().cmd;
}

Submission Submitter::submit(Cmd& cmd) {
  Entry& entry = entry_of(cmd);
  if (*entry.fence) throw Error("a command buffer submitted twice");
  cmd.buffer_.end();
  const ::vk::CommandBuffer buffer = cmd.raw();
  // A fence waited for before, reset, else a new one: creating a fence costs about 0.4 ms on this driver.
  ::vk::raii::Fence fence = nullptr;
  if (free_fences_.empty()) {
    fence = ::vk::raii::Fence(context_.device(), ::vk::FenceCreateInfo{});
  } else {
    fence = std::move(free_fences_.back());
    free_fences_.pop_back();
    context_.device().resetFences(*fence);
  }
  ::vk::SubmitInfo info{};
  info.commandBufferCount = 1;
  info.pCommandBuffers = &buffer;
  queue_.submit(info, *fence);
  entry.fence = std::move(fence);
  return Submission{entry.id};
}

void Submitter::wait(Submission submission) {
  for (auto entry = entries_.begin(); entry != entries_.end(); ++entry) {
    if (entry->id != submission.id) continue;
    if (!*entry->fence) throw Error("wait for a command buffer that was not submitted");
    // Polled first, so that the host sees a short submission's completion within microseconds (a blocking
    // vkWaitForFences returns about 0.25 ms late on this driver), then waited for blocking once kPoll has passed.
    const auto start = std::chrono::steady_clock::now();
    ::vk::Result result = entry->fence.getStatus();
    while (result == ::vk::Result::eNotReady && std::chrono::steady_clock::now() - start < kPoll) {
      result = entry->fence.getStatus();
    }
    if (result == ::vk::Result::eNotReady) result = context_.device().waitForFences(*entry->fence, VK_TRUE, UINT64_MAX);
    if (result != ::vk::Result::eSuccess) {
      throw Error("vkWaitForFences returned " + ::vk::to_string(result) + " for a submission");
    }
    free_fences_.push_back(std::move(entry->fence));
    entries_.erase(entry);  // its command buffer freed, its fence kept for a later submission
    return;
  }
  throw Error("wait for a submission that was already waited for, or that is not of this queue");
}

bool Submitter::finished(Submission submission) const {
  for (const Entry& entry : entries_) {
    if (entry.id == submission.id) return *entry.fence && entry.fence.getStatus() == ::vk::Result::eSuccess;
  }
  return true;
}

size_t Submitter::recording() const {
  size_t count = 0;
  for (const Entry& entry : entries_) count += *entry.fence ? 0 : 1;
  return count;
}

size_t Submitter::submitted() const { return entries_.size() - recording(); }

Submitter::Entry& Submitter::entry_of(const Cmd& cmd) {
  for (Entry& entry : entries_) {
    if (&entry.cmd == &cmd) return entry;
  }
  throw Error("a command buffer that is not of this queue (begin() gives one)");
}

void Submitter::discard(const Cmd& cmd) {
  for (auto entry = entries_.begin(); entry != entries_.end(); ++entry) {
    if (&entry->cmd == &cmd && !*entry->fence) {
      entries_.erase(entry);
      return;
    }
  }
}

}  // namespace bk::vk
