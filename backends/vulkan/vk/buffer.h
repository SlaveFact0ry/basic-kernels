// Buffers of bk_vk: device-local buffers that commands and shaders use, host-visible staging buffers, and the
// runner's own transfers through them (upload, download, fill).
//
// Derived from Cross-Platform-AI (https://github.com/Pseudo-Lab/Cross-Platform-AI), commit
// 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051, MIT License (THIRD_PARTY_NOTICES.md): the BufferResource struct, the
// createBuffer and writeBuffer functions and the staging pattern (upload copy, transfer -> compute barrier,
// compute -> transfer barrier, download copy, transfer -> host barrier) of examples/13-multiple-dispatches/main.cpp.
// Modifications: a class with factory functions for the two kinds of buffer instead of one function with usage and
// memory flags; a staging buffer stays mapped for its lifetime instead of
// being mapped per write, and prefers host-cached memory; buffer ranges (offset and size) instead of whole buffers;
// the transfers are separate command buffers of their own (Transfers), each beginning with a barrier from every
// earlier compute-shader and transfer write, instead of steps of the op's one command buffer; fill is new.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include "vk/vulkan.h"

namespace bk::vk {

class Cmd;
class Context;
class Submitter;

// A range of a buffer: what a command reads or writes and what a descriptor binds.
struct BufferRange {
  ::vk::Buffer buffer;
  ::vk::DeviceSize offset = 0;
  ::vk::DeviceSize bytes = 0;
};

// A buffer with memory of its own (the original's BufferResource), freed when destroyed.
class Buffer {
 public:
  // A device-local buffer of `bytes` bytes, more than 0, for storage-buffer descriptors and as the source and the
  // destination of transfers. Its contents are undefined until something writes them.
  static Buffer device_local(const Context& context, ::vk::DeviceSize bytes);

  // A host-visible, host-coherent buffer of `bytes` bytes, more than 0, as the source and the destination of
  // transfers, mapped for as long as it exists. Host-cached memory is preferred, so that the host reads what a
  // download copied into it at the speed of its own memory.
  static Buffer staging(const Context& context, ::vk::DeviceSize bytes);

  ::vk::Buffer get() const { return *buffer_; }
  ::vk::DeviceSize bytes() const { return bytes_; }

  // The range of `bytes` bytes at `offset`; one that does not fit in the buffer is a bk::Error.
  BufferRange range(::vk::DeviceSize offset, ::vk::DeviceSize bytes) const;
  BufferRange whole() const { return {*buffer_, 0, bytes_}; }

  // The mapped memory of a staging buffer; nullptr for a device-local one.
  std::byte* mapped() const { return mapped_; }

 private:
  Buffer(const Context& context, ::vk::DeviceSize bytes, ::vk::BufferUsageFlags usage,
         ::vk::MemoryPropertyFlags required, ::vk::MemoryPropertyFlags preferred, bool map);

  // Destroyed in reverse order: the buffer before the memory bound to it.
  ::vk::raii::DeviceMemory memory_ = nullptr;
  ::vk::raii::Buffer buffer_ = nullptr;
  ::vk::DeviceSize bytes_ = 0;
  std::byte* mapped_ = nullptr;
};

// The runner's own transfers between host memory and device buffers: each one command buffer, submitted and waited
// for before the call returns, through one staging buffer that grows to the largest transfer and is reused. Each
// command buffer begins with barrier_before_transfers (vk/cmd.h: every compute-shader and transfer write submitted
// before it is visible to its transfers; the compute -> transfer barrier the original records before its download
// copy) and ends with barrier_after_transfers (its transfer writes visible to the dispatches and transfers submitted
// later; the original's transfer -> compute barrier after its upload copies), a download with a transfer -> host
// barrier instead, so that the host reads what it copied.
class Transfers {
 public:
  Transfers(const Context& context, Submitter& submitter);

  // One command buffer of the runner's own transfers, which record records between the two barriers.
  void commands(const std::function<void(Cmd&)>& record);

  void upload(const void* host, const BufferRange& to);  // to.bytes bytes from host into the range
  void download(const BufferRange& from, void* host);    // from.bytes bytes of the range into host
  void fill(const BufferRange& to, uint32_t word);       // every 32-bit word of the range set to word

 private:
  // The staging buffer, at least `bytes` bytes long (more than 0).
  const Buffer& staging(::vk::DeviceSize bytes);

  const Context& context_;
  Submitter& submitter_;
  std::optional<Buffer> staging_;
};

}  // namespace bk::vk
