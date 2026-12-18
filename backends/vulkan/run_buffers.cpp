#include "run_buffers.h"

#include "bk/error.h"
#include "vk/cmd.h"

namespace bk::vk {

static_assert(kGuardBytes % 256 == 0,
              "the payload's offset is a multiple of minStorageBufferOffsetAlignment, which Vulkan bounds by 256");

GuardedBuffer::GuardedBuffer(Device& device, size_t bytes, uint32_t word, std::string role, std::string name)
    : device_(device),
      buffer_(Buffer::device_local(device.context, kGuardBytes + bytes + kGuardBytes)),
      bytes_(bytes),
      word_(word),
      role_(std::move(role)),
      name_(std::move(name)) {
  // Zero-filled when allocated, so that a byte nothing writes reads 0 and not what an earlier allocation left; the
  // three fills write disjoint ranges, so they need no barrier between them.
  device.transfers.commands([this](Cmd& cmd) {
    cmd.fill(buffer_.range(0, kGuardBytes), word_);
    cmd.fill(payload(), 0);
    cmd.fill(buffer_.range(kGuardBytes + bytes_, kGuardBytes), word_);
  });
}

void GuardedBuffer::upload(const std::vector<std::byte>& host) {
  if (host.size() != bytes_) {
    throw Error("upload of " + std::to_string(host.size()) + " bytes to a buffer of " + std::to_string(bytes_));
  }
  device_.transfers.upload(host.data(), payload());
}

void GuardedBuffer::download(std::vector<std::byte>& host) const {
  host.resize(bytes_);
  device_.transfers.download(payload(), host.data());
}

void GuardedBuffer::fill_zero() { device_.transfers.fill(payload(), 0); }

GuardRegions GuardedBuffer::guards() const {
  GuardRegions regions{.role = role_,
                       .name = name_,
                       .elements = static_cast<int64_t>(bytes_ / kElementBytes),
                       .word = word_,
                       .before = std::vector<std::byte>(kGuardBytes),
                       .after = std::vector<std::byte>(kGuardBytes)};
  device_.transfers.download(buffer_.range(0, kGuardBytes), regions.before.data());
  device_.transfers.download(buffer_.range(kGuardBytes + bytes_, kGuardBytes), regions.after.data());
  return regions;
}

RunBuffers::RunBuffers(Device& device, const Case& case_, const std::vector<HostTensor>& inputs) : device_(device) {
  inputs_.reserve(case_.inputs().size());
  for (size_t i = 0; i < case_.inputs().size(); ++i) {
    const std::string& name = case_.inputs()[i].name;
    inputs_.emplace_back(name, GuardedBuffer(device, inputs[i].data.size(), guard_word(created_++),
                                             case_.in_place(name) ? "in-place tensor" : "input", name));
    inputs_.back().second.upload(inputs[i].data);
  }
  outputs_.reserve(case_.expected().size());
  for (const ExpectedEntry& entry : case_.expected()) {
    if (case_.in_place(entry.name)) continue;
    outputs_.emplace_back(entry.name,
                          GuardedBuffer(device, static_cast<size_t>(element_count(entry.shape)) * kElementBytes,
                                        guard_word(created_++), "output", entry.name));
  }
}

GuardedBuffer& RunBuffers::input(std::string_view name) {
  for (auto& [tensor, buffer] : inputs_) {
    if (tensor == name) return buffer;
  }
  throw Error("no input " + quote(name));
}

GuardedBuffer& RunBuffers::output(std::string_view name) {
  for (auto& [tensor, buffer] : outputs_) {
    if (tensor == name) return buffer;
  }
  return input(name);  // in place
}

GuardedBuffer& RunBuffers::add_scratch(std::string_view name, size_t bytes) {
  scratch_.emplace_back(std::string(name),
                        GuardedBuffer(device_, bytes, guard_word(created_++), "scratch buffer", std::string(name)));
  return scratch_.back().second;
}

std::vector<GuardRegions> RunBuffers::guards() const {
  std::vector<GuardRegions> regions;
  for (const auto* buffers : {&inputs_, &outputs_}) {
    for (const auto& [name, buffer] : *buffers) regions.push_back(buffer.guards());
  }
  for (const auto& [name, buffer] : scratch_) regions.push_back(buffer.guards());
  return regions;
}

}  // namespace bk::vk
