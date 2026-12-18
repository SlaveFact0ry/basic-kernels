// The recording of one command buffer of bk_vk (Cmd), begun by Submitter::begin: the low-level functions a per-op
// host file calls in its own order (CONTEXT §7: the host file, not the wrapper, decides how a dispatch is split,
// where the barriers go and where a submission ends), and that the runner records for its own transfers.
//
// Derived from Cross-Platform-AI (https://github.com/Pseudo-Lab/Cross-Platform-AI), commit
// 410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051, MIT License (THIRD_PARTY_NOTICES.md): the commands of recordCommandBuffer
// in examples/13-multiple-dispatches/main.cpp (bindPipeline, bindDescriptorSets, pushConstants, dispatch,
// copyBuffer, pipelineBarrier with buffer memory barriers) and, from the code blocks of
// examples/13-multiple-dispatches/README.md, the compute -> compute barrier between two dispatches
// (intermediateBarrier) and the binding of another descriptor set before the second dispatch. Modifications: one
// function per command instead of one fixed sequence; bind and push take a Pipeline and a DescriptorSet (vk/pipeline.h)
// and check that they belong together and that the push constants fit; the compute -> compute barrier also orders a
// write after an earlier write (shader write -> shader read and write), and has a form for every buffer (a global
// memory barrier) besides the README's buffer range; push constants of any size; fill (vkCmdFillBuffer), raw access
// and the barriers around the runner's transfers are new.
#pragma once

#include <cstdint>
#include <type_traits>

#include "vk/buffer.h"
#include "vk/pipeline.h"
#include "vk/vulkan.h"

namespace bk::vk {

class Cmd {
 public:
  explicit Cmd(::vk::raii::CommandBuffer buffer) : buffer_(std::move(buffer)) {}

  // Binds a compute pipeline and a descriptor set of it at set 0. Another set bound later replaces it for the
  // dispatches recorded after (the README's second dispatch: same pipeline, the second set). The set must be one of
  // the pipeline's (OpCtx::descriptor_set with it).
  void bind(const Pipeline& pipeline, const DescriptorSet& set);
  void bind(::vk::Pipeline pipeline, ::vk::PipelineLayout layout, ::vk::DescriptorSet set);

  // Sets `bytes` bytes of push constants at `offset` for the compute stage, from values. The values are copied into
  // the command buffer when this is called.
  void push(::vk::PipelineLayout layout, uint32_t offset, uint32_t bytes, const void* values);
  // values as the pipeline's push constants, from offset 0: sizeof(T) at most its .push_bytes.
  template <typename T>
  void push(const Pipeline& pipeline, const T& values) {
    static_assert(std::is_trivially_copyable_v<T>, "push constants are copied byte for byte");
    push(pipeline, &values, sizeof(T));
  }

  // A dispatch of x * y * z workgroups of the bound pipeline.
  void dispatch(uint32_t x, uint32_t y, uint32_t z);

  // Compute -> compute, between two dispatches: every compute-shader write recorded before is visible to the
  // compute-shader reads and writes recorded after (a later dispatch reads what an earlier one wrote, or overwrites
  // it), in every buffer.
  void barrier();
  // The same for the writes to one buffer range only.
  void barrier(const BufferRange& range);
  // A memory barrier: the accesses `src_access` of the stages `src_stages` recorded before it are visible to the
  // accesses `dst_access` of the stages `dst_stages` recorded after it.
  void barrier(::vk::PipelineStageFlags src_stages, ::vk::AccessFlags src_access, ::vk::PipelineStageFlags dst_stages,
               ::vk::AccessFlags dst_access);

  // Sets every 32-bit word of range to word (a transfer: vkCmdFillBuffer; the offset and the size are multiples of
  // 4). Nothing for an empty range.
  void fill(const BufferRange& range, uint32_t word);

  // Copies `from` into `to`, two ranges of the same size that do not overlap (a transfer: vkCmdCopyBuffer). Nothing
  // for empty ranges.
  void copy(const BufferRange& from, const BufferRange& to);

  // The command buffer, for a command the functions above do not record; its synchronisation is then the caller's.
  ::vk::CommandBuffer raw() const { return *buffer_; }

 private:
  friend class Submitter;  // ends the recording
  friend class Timer;      // writes the timestamps

  void push(const Pipeline& pipeline, const void* values, size_t bytes);

  ::vk::raii::CommandBuffer buffer_;
  uint32_t timer_slot_ = ~0u;  // the Timer's queries of this command buffer
};

// The barriers around the runner's own transfers (vk/buffer.h Transfers, and the restore and the poison between
// iterations): before them, every compute-shader and transfer write recorded or submitted earlier is made visible to
// the transfer reads and writes; after them, their transfer writes to the compute-shader and transfer reads and
// writes recorded or submitted later (the op's dispatches, the next transfer).
void barrier_before_transfers(Cmd& cmd);
void barrier_after_transfers(Cmd& cmd);

}  // namespace bk::vk
