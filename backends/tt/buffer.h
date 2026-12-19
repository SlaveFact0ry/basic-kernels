// The device buffers of a bk_tt run: one per tensor, in the card's DRAM, with guard pages before and after its
// tiles (bk/guard.h, widened for TT).
//
// A buffer is interleaved (the pinned TT-Metalium's default for DRAM): one page per tile of its layout (layout.h),
// page p in DRAM bank p % B at offset (p / B) * page size from the buffer's address in that bank, B the device's DRAM
// banks (8 on a p150a). A kernel reaches its pages through an interleaved address generator (TensorAccessor) built
// from a base address, with the same rule (tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h at the pinned
// commit). So the buffer holds G guard pages, then the tensor's tiles, then G guard pages, G a multiple of B, and a
// kernel is given payload_address(), the address G / B pages into every bank: its page i is then the buffer's page
// G + i, in the same bank, for every i, so
// - a kernel that reads or writes up to G pages past its last page reaches the guard after the end;
// - one that goes up to G pages before its first page, with a page index that wraps around below 0 (the address
//   generators take a uint32 page index), reaches the guard before the start: page 2^32 - k is in bank
//   (2^32 - k) % B at offset (2^32 / B - ceil(k / B)) * page size, which the 32-bit address arithmetic wraps to
//   -ceil(k / B) * page size, the bank and offset of page -k, when B is a power of 2 that divides the page size (8
//   banks, pages of 2048 or 4096 bytes on a p150a);
// - the buffer's own address (MeshBuffer::address()) is the guard before the start, never the tensor.
// G is the smallest multiple of B whose pages hold kGuardElements elements or more (8 pages, 8192 elements, for 1024-
// element tiles and 8 banks).
//
// Not caught: a write into the tiles' padding (inside the payload pages; an output's padding is dropped when it is
// downloaded); an access more than G pages away, which lands in another buffer or in none; an access within a page at
// an offset past its end (the next page's bytes in that bank belong to page i + B).
//
// The markers: guard_word(i) in each 32-bit element (Float32, Int32), guard_word16(i) in each 16-bit one (Float16_b), i
// counting the buffers of the run from 0 in the order they are created. When created, a buffer is written whole: its
// guards with the marker, its tiles with 0. Every later write and read moves a region of it (whole pages): write and
// read the tiles alone, guards each guard's pages, so that after that nothing but a kernel writes a guard.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "bk/guard.h"
#include "device.h"
#include "layout.h"

namespace tt::tt_metal::distributed {
class MeshBuffer;
}

namespace bk::tt {

class DeviceBuffer {
 public:
  // Allocates the buffer of layout on device, the index-th of the run (its marker), and writes its guards and its
  // zero tiles. role and name are for the guards' messages ("input", "x"). Throws Error naming why it could not.
  DeviceBuffer(Device& device, TensorLayout layout, size_t index, std::string role, std::string name);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&&) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&&) = delete;

  const TensorLayout& layout() const { return layout_; }
  const std::string& role() const { return role_; }  // "input", "output", "in-place tensor", "scratch buffer"

  // Writes the tiles (layout().bytes() of them, as tilize gives them); returns once the device holds them.
  void write(std::span<const std::byte> tiles);

  // The tiles as the device holds them now (layout().bytes()).
  std::vector<std::byte> read();

  // Both guards as the device holds them now.
  GuardRegions guards();

  // The address a kernel's address generator takes for this tensor: G / B pages past the buffer's address.
  uint32_t payload_address() const;

  // The buffer itself, for the compile-time arguments of a kernel's address generator (TensorAccessorArgs of its
  // device buffer: interleaved, its banks, its page size). Its address() is the guard before the start: a kernel
  // takes payload_address().
  ::tt::tt_metal::distributed::MeshBuffer& mesh_buffer() const { return *buffer_; }

  size_t guard_pages() const { return guard_pages_; }  // G
  uint32_t marker() const { return marker_; }

 private:
  void write_all(std::span<const std::byte> tiles);
  std::vector<std::byte> read_pages(size_t first_page, size_t bytes);
  void transfer(size_t first_page, std::byte* data, size_t bytes, bool to_device);

  Device* device_;
  TensorLayout layout_;
  std::string role_, name_;
  uint32_t marker_;
  size_t banks_, guard_pages_, page_bytes_;
  std::shared_ptr<::tt::tt_metal::distributed::MeshBuffer> buffer_;
};

}  // namespace bk::tt
