// Derived from Cross-Platform-AI, commit 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051 (MIT License): source, scope and
// modifications in buffer.h.
#include "vk/buffer.h"

#include <cstring>
#include <string>

#include "bk/error.h"
#include "vk/cmd.h"
#include "vk/context.h"
#include "vk/submit.h"

namespace bk::vk {
namespace {

// The barrier at the start of each of the runner's transfers: every compute-shader write and every transfer write
// before it is made visible to the transfer reads and writes after it (and every compute-shader read before it is
// ordered before them).
void after_device_work(Cmd& cmd) {
  cmd.barrier(::vk::PipelineStageFlagBits::eComputeShader | ::vk::PipelineStageFlagBits::eTransfer,
              ::vk::AccessFlagBits::eShaderWrite | ::vk::AccessFlagBits::eTransferWrite,
              ::vk::PipelineStageFlagBits::eTransfer,
              ::vk::AccessFlagBits::eTransferRead | ::vk::AccessFlagBits::eTransferWrite);
}

}  // namespace

Buffer::Buffer(const Context& context, ::vk::DeviceSize bytes, ::vk::BufferUsageFlags usage,
               ::vk::MemoryPropertyFlags required, ::vk::MemoryPropertyFlags preferred, bool map)
    : bytes_(bytes) {
  if (bytes == 0) throw Error("a Vulkan buffer of 0 bytes");
  ::vk::BufferCreateInfo info{};
  info.size = bytes;
  info.usage = usage;
  info.sharingMode = ::vk::SharingMode::eExclusive;
  buffer_ = ::vk::raii::Buffer(context.device(), info);

  const ::vk::MemoryRequirements requirements = buffer_.getMemoryRequirements();
  ::vk::MemoryAllocateInfo allocation{};
  allocation.allocationSize = requirements.size;
  allocation.memoryTypeIndex = context.memory_type(requirements.memoryTypeBits, required, preferred);
  memory_ = ::vk::raii::DeviceMemory(context.device(), allocation);
  buffer_.bindMemory(*memory_, 0);
  if (map) mapped_ = static_cast<std::byte*>(memory_.mapMemory(0, bytes));  // unmapped when the memory is freed
}

Buffer Buffer::device_local(const Context& context, ::vk::DeviceSize bytes) {
  return Buffer(context, bytes,
                ::vk::BufferUsageFlagBits::eStorageBuffer | ::vk::BufferUsageFlagBits::eTransferSrc |
                    ::vk::BufferUsageFlagBits::eTransferDst,
                ::vk::MemoryPropertyFlagBits::eDeviceLocal, {}, false);
}

Buffer Buffer::staging(const Context& context, ::vk::DeviceSize bytes) {
  return Buffer(context, bytes, ::vk::BufferUsageFlagBits::eTransferSrc | ::vk::BufferUsageFlagBits::eTransferDst,
                ::vk::MemoryPropertyFlagBits::eHostVisible | ::vk::MemoryPropertyFlagBits::eHostCoherent,
                ::vk::MemoryPropertyFlagBits::eHostCached, true);
}

BufferRange Buffer::range(::vk::DeviceSize offset, ::vk::DeviceSize bytes) const {
  if (offset > bytes_ || bytes > bytes_ - offset) {
    throw Error("the range of " + std::to_string(bytes) + " bytes at " + std::to_string(offset) +
                " does not fit in a buffer of " + std::to_string(bytes_) + " bytes");
  }
  return {*buffer_, offset, bytes};
}

Transfers::Transfers(const Context& context, Submitter& submitter) : context_(context), submitter_(submitter) {}

const Buffer& Transfers::staging(::vk::DeviceSize bytes) {
  if (!staging_ || staging_->bytes() < bytes) {
    staging_.reset();  // the old one freed before the larger one is allocated
    staging_.emplace(Buffer::staging(context_, bytes));
  }
  return *staging_;
}

void Transfers::upload(const void* host, const BufferRange& to) {
  if (to.bytes == 0) return;
  const Buffer& staging = this->staging(to.bytes);
  std::memcpy(staging.mapped(), host, to.bytes);  // host-coherent, and visible to the queue once submitted
  submitter_.run([&](Cmd& cmd) {
    after_device_work(cmd);
    cmd.copy(staging.range(0, to.bytes), to);
  });
}

void Transfers::download(const BufferRange& from, void* host) {
  if (from.bytes == 0) return;
  const Buffer& staging = this->staging(from.bytes);
  submitter_.run([&](Cmd& cmd) {
    after_device_work(cmd);
    cmd.copy(from, staging.range(0, from.bytes));
    cmd.barrier(::vk::PipelineStageFlagBits::eTransfer, ::vk::AccessFlagBits::eTransferWrite,
                ::vk::PipelineStageFlagBits::eHost, ::vk::AccessFlagBits::eHostRead);
  });
  std::memcpy(host, staging.mapped(), from.bytes);
}

void Transfers::fill(const BufferRange& to, uint32_t word) {
  if (to.bytes == 0) return;
  submitter_.run([&](Cmd& cmd) {
    after_device_work(cmd);
    cmd.fill(to, word);
  });
}

}  // namespace bk::vk
