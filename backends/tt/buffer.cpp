#include "buffer.h"

#include <cstring>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <utility>

#include "bk/error.h"

namespace bk::tt {
namespace {

namespace distributed = ::tt::tt_metal::distributed;
using ::tt::tt_metal::BufferType;

constexpr size_t kTileElements = TensorLayout::kTile * TensorLayout::kTile;

size_t guard_pages_for(size_t banks) {
  const size_t pages = (kGuardElements + kTileElements - 1) / kTileElements;  // whole tiles of kGuardElements or more
  return (pages + banks - 1) / banks * banks;
}

}  // namespace

DeviceBuffer::DeviceBuffer(Device& device, TensorLayout layout, size_t index, std::string role, std::string name)
    : device_(&device),
      layout_(std::move(layout)),
      role_(std::move(role)),
      name_(std::move(name)),
      marker_(layout_.element_bytes() == 2 ? guard_word16(index) : guard_word(index)),
      banks_(0),
      guard_pages_(0),
      page_bytes_(layout_.tile_bytes()) {
  auto& mesh = device.mesh();
  try {
    const auto& allocator = mesh.allocator();
    banks_ = allocator->get_num_banks(BufferType::DRAM);
    const size_t alignment = allocator->get_alignment(BufferType::DRAM);
    if (banks_ == 0 || page_bytes_ % alignment != 0) {
      throw Error("the device has " + std::to_string(banks_) + " DRAM banks and a DRAM alignment of " +
                  std::to_string(alignment) + " bytes; a tile page of " + std::to_string(page_bytes_) +
                  " bytes needs banks and an alignment that divides it");
    }
    guard_pages_ = guard_pages_for(banks_);
    const size_t pages = 2 * guard_pages_ + static_cast<size_t>(layout_.num_tiles());
    distributed::DeviceLocalBufferConfig local;  // interleaved (no sharding arguments)
    local.page_size = page_bytes_;
    local.buffer_type = BufferType::DRAM;
    buffer_ =
        distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = pages * page_bytes_}, local, &mesh);
  } catch (const Error&) {
    throw;
  } catch (const std::exception& error) {
    throw Error("cannot allocate the device buffer of " + role_ + " " + quote(name_) + " (" +
                std::to_string(layout_.num_tiles()) + " tiles): " + tt_message(error));
  }
  write_all(std::vector<std::byte>(layout_.bytes()));
}

DeviceBuffer::~DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(DeviceBuffer&&) noexcept = default;

void DeviceBuffer::write(std::span<const std::byte> tiles) {
  if (tiles.size() != layout_.bytes()) {
    throw Error("the tiles of " + role_ + " " + quote(name_) + " are " + std::to_string(tiles.size()) + " bytes, not " +
                std::to_string(layout_.bytes()));
  }
  write_all(tiles);
}

std::vector<std::byte> DeviceBuffer::read() {
  std::vector<std::byte> all = read_all();
  const size_t guard_bytes = guard_pages_ * page_bytes_;
  return {all.begin() + static_cast<std::ptrdiff_t>(guard_bytes),
          all.begin() + static_cast<std::ptrdiff_t>(guard_bytes + layout_.bytes())};
}

GuardRegions DeviceBuffer::guards() {
  const std::vector<std::byte> all = read_all();
  const size_t guard_bytes = guard_pages_ * page_bytes_;
  const auto at = [&all](size_t offset) { return all.begin() + static_cast<std::ptrdiff_t>(offset); };
  return {.role = role_,
          .name = name_,
          .elements = element_count(layout_.shape()),
          .word = marker_,
          .before = std::vector<std::byte>(at(0), at(guard_bytes)),
          .after = std::vector<std::byte>(at(guard_bytes + layout_.bytes()), at(2 * guard_bytes + layout_.bytes())),
          .element_bytes = layout_.element_bytes(),
          .guard_elements = guard_pages_ * kTileElements,
          .stored_elements = layout_.num_tiles() * static_cast<int64_t>(kTileElements)};
}

uint32_t DeviceBuffer::payload_address() const {
  return static_cast<uint32_t>(buffer_->address() + guard_pages_ / banks_ * page_bytes_);
}

void DeviceBuffer::write_all(std::span<const std::byte> tiles) {
  const std::vector<std::byte> guard = guard_region(marker_, layout_.element_bytes(), guard_pages_ * kTileElements);
  std::vector<std::byte> all;
  all.reserve(2 * guard.size() + tiles.size());
  all.insert(all.end(), guard.begin(), guard.end());
  all.insert(all.end(), tiles.begin(), tiles.end());
  all.insert(all.end(), guard.begin(), guard.end());
  try {
    distributed::EnqueueWriteMeshBuffer(device_->mesh().mesh_command_queue(), buffer_, all, true);
  } catch (const std::exception& error) {
    throw Error("cannot write the device buffer of " + role_ + " " + quote(name_) + ": " + tt_message(error));
  }
}

std::vector<std::byte> DeviceBuffer::read_all() {
  std::vector<std::byte> all;
  try {
    distributed::EnqueueReadMeshBuffer(device_->mesh().mesh_command_queue(), all, buffer_, true);
  } catch (const std::exception& error) {
    throw Error("cannot read the device buffer of " + role_ + " " + quote(name_) + ": " + tt_message(error));
  }
  const size_t wanted = (2 * guard_pages_ * page_bytes_) + layout_.bytes();
  if (all.size() != wanted) {
    throw Error("the device buffer of " + role_ + " " + quote(name_) + " was read as " + std::to_string(all.size()) +
                " bytes, not " + std::to_string(wanted));
  }
  return all;
}

}  // namespace bk::tt
