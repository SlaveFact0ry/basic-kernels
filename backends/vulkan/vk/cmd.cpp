// Derived from Cross-Platform-AI, commit 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051 (MIT License): source, scope and
// modifications in cmd.h.
#include "vk/cmd.h"

#include <string>

#include "bk/error.h"

namespace bk::vk {

void Cmd::bind(const Pipeline& pipeline, const DescriptorSet& set) {
  if (&set.pipeline() != &pipeline) {
    throw Error("bind: the descriptor set is one of pipeline " + quote(set.pipeline().shader()) + ", not of " +
                quote(pipeline.shader()));
  }
  bind(pipeline.get(), pipeline.layout(), set.get());
}

void Cmd::push(const Pipeline& pipeline, const void* values, size_t bytes) {
  if (bytes > pipeline.info().push_bytes) {
    throw Error("push of " + std::to_string(bytes) + " bytes to pipeline " + quote(pipeline.shader()) +
                ", whose push constants are " + std::to_string(pipeline.info().push_bytes) + " bytes (.push_bytes)");
  }
  push(pipeline.layout(), 0, static_cast<uint32_t>(bytes), values);
}

void Cmd::bind(::vk::Pipeline pipeline, ::vk::PipelineLayout layout, ::vk::DescriptorSet set) {
  buffer_.bindPipeline(::vk::PipelineBindPoint::eCompute, pipeline);
  buffer_.bindDescriptorSets(::vk::PipelineBindPoint::eCompute, layout, 0, set, {});
}

void Cmd::push(::vk::PipelineLayout layout, uint32_t offset, uint32_t bytes, const void* values) {
  buffer_.pushConstants<uint8_t>(layout, ::vk::ShaderStageFlagBits::eCompute, offset,
                                 ::vk::ArrayProxy<const uint8_t>(bytes, static_cast<const uint8_t*>(values)));
}

void Cmd::dispatch(uint32_t x, uint32_t y, uint32_t z) { buffer_.dispatch(x, y, z); }

void Cmd::barrier() {
  barrier(::vk::PipelineStageFlagBits::eComputeShader, ::vk::AccessFlagBits::eShaderWrite,
          ::vk::PipelineStageFlagBits::eComputeShader,
          ::vk::AccessFlagBits::eShaderRead | ::vk::AccessFlagBits::eShaderWrite);
}

void Cmd::barrier(const BufferRange& range) {
  ::vk::BufferMemoryBarrier barrier{};
  barrier.srcAccessMask = ::vk::AccessFlagBits::eShaderWrite;
  barrier.dstAccessMask = ::vk::AccessFlagBits::eShaderRead | ::vk::AccessFlagBits::eShaderWrite;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.buffer = range.buffer;
  barrier.offset = range.offset;
  barrier.size = range.bytes;
  buffer_.pipelineBarrier(::vk::PipelineStageFlagBits::eComputeShader, ::vk::PipelineStageFlagBits::eComputeShader, {},
                          {}, barrier, {});
}

void Cmd::barrier(::vk::PipelineStageFlags src_stages, ::vk::AccessFlags src_access,
                  ::vk::PipelineStageFlags dst_stages, ::vk::AccessFlags dst_access) {
  ::vk::MemoryBarrier barrier{};
  barrier.srcAccessMask = src_access;
  barrier.dstAccessMask = dst_access;
  buffer_.pipelineBarrier(src_stages, dst_stages, {}, barrier, {}, {});
}

void Cmd::fill(const BufferRange& range, uint32_t word) {
  if (range.bytes == 0) return;
  if (range.offset % 4 != 0 || range.bytes % 4 != 0) {
    throw Error("fill of " + std::to_string(range.bytes) + " bytes at " + std::to_string(range.offset) +
                ": both must be multiples of 4");
  }
  buffer_.fillBuffer(range.buffer, range.offset, range.bytes, word);
}

void Cmd::copy(const BufferRange& from, const BufferRange& to) {
  if (from.bytes != to.bytes) {
    throw Error("copy of " + std::to_string(from.bytes) + " bytes into a range of " + std::to_string(to.bytes));
  }
  if (from.bytes == 0) return;
  ::vk::BufferCopy region{};
  region.srcOffset = from.offset;
  region.dstOffset = to.offset;
  region.size = from.bytes;
  buffer_.copyBuffer(from.buffer, to.buffer, region);
}

void barrier_before_transfers(Cmd& cmd) {
  cmd.barrier(::vk::PipelineStageFlagBits::eComputeShader | ::vk::PipelineStageFlagBits::eTransfer,
              ::vk::AccessFlagBits::eShaderWrite | ::vk::AccessFlagBits::eTransferWrite,
              ::vk::PipelineStageFlagBits::eTransfer,
              ::vk::AccessFlagBits::eTransferRead | ::vk::AccessFlagBits::eTransferWrite);
}

void barrier_after_transfers(Cmd& cmd) {
  cmd.barrier(::vk::PipelineStageFlagBits::eTransfer, ::vk::AccessFlagBits::eTransferWrite,
              ::vk::PipelineStageFlagBits::eComputeShader | ::vk::PipelineStageFlagBits::eTransfer,
              ::vk::AccessFlagBits::eShaderRead | ::vk::AccessFlagBits::eShaderWrite |
                  ::vk::AccessFlagBits::eTransferRead | ::vk::AccessFlagBits::eTransferWrite);
}

}  // namespace bk::vk
