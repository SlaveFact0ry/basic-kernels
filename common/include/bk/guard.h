// Guard regions around the device buffers that a kernel run hands to the op: the policy every runner follows (their
// size, their contents, their check and its message). The backend places and downloads them (CUDA: device.cu); the
// driver checks them after every launch, outside the timer (driver.h).
//
// A kernel run allocates every buffer the op can reach, each input, each output (an in-place tensor once) and each
// scratch buffer, with kGuardElements elements before and after its payload, and hands the op the payload's
// address. Every element of both guards holds the buffer's marker, guard_word(i): a float32 quiet NaN whose payload
// is i, the buffer's place in the run. So
// - a read of up to kGuardElements elements before the start or after the end of a buffer reads NaN, which
//   arithmetic and copies carry into an output, where the comparison fails it as not finite (CONTEXT §8);
// - a write there changes a marker, and the driver's check after the launch ends the run with exit 1
//   (guard_problem). Each buffer has a marker of its own, so a kernel that copies another buffer's guard into this
//   one (an off-by-one gather) changes it as well.
//
// The size: an off-by-one bound reads or writes one element past either end; a grid rounded up to whole blocks
// without a bound check reaches up to one block past the end, at most 1024 threads of a few elements each (4 with
// float4 accesses). kGuardElements = 4096 covers both, so such an access is caught by the marker check itself and not
// by the accident of what the allocator placed next. Not caught: an access farther away (a wrong stride, a wrong
// base offset), which lands in another allocation or in none (the latter an illegal address that the backend
// reports, exit 1); a write of the marker's own bits; a read whose NaN the kernel drops (fmaxf(x, 0) and
// x > 0 ? x : 0 are 0 for a NaN x). A write into an input's payload is not a guard's to find: the check of the inputs
// after the last launch finds it (driver.h), unless a later store puts the bytes back before the run ends.
//
// A backend whose buffers are laid out otherwise keeps the rule and widens it (GuardRegions): bk_tt's buffers are
// tiles, one page each, spread over the DRAM banks, so its guards are whole pages (kGuardElements or more elements on
// each side) and its payload holds the tiles' padding as well (backends/tt/buffer.h); a buffer of 16-bit elements
// (Float16_b) has a 16-bit marker, guard_word16.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "bk/tensor.h"

namespace bk {

inline constexpr size_t kGuardElements = 4096;
inline constexpr size_t kGuardBytes = kGuardElements * kElementBytes;  // 16 KiB on each side of a payload

// The marker of the index-th guarded buffer of a run: the quiet NaN 0x7fc5a000 + index % 4096. It is none of the NaNs
// that float32 arithmetic produces (0x7fffffff on CUDA devices, 0x7fc00000, 0xffc00000) nor the poison of the
// outputs (0xffffffff), so a NaN written over it changes it.
uint32_t guard_word(size_t index);

// The marker of the index-th guarded buffer of a run whose elements are 16 bits wide: the bfloat16 quiet NaN
// 0x7fc6 + index % 56 (0x7fc6 to 0x7ffd). It is none of the upper halves of the float32 NaNs above (0x7fff, 0x7fc0,
// 0xffc0), which a conversion to bfloat16 keeps, nor the poison of the outputs (0xffff), nor the upper half of a
// 32-bit marker (0x7fc5), so that a 32-bit guard converted into this buffer changes it.
uint16_t guard_word16(size_t index);

// One guard region of word: kGuardBytes bytes, each element word in little-endian order.
std::vector<std::byte> guard_region(uint32_t word);

// A guard region of elements elements of element_bytes bytes (4, or 2: the low 16 bits of word), each word in
// little-endian order.
std::vector<std::byte> guard_region(uint32_t word, size_t element_bytes, size_t elements);

// A guarded buffer and its two guard regions as the device holds them now (Iterations::guards, driver.h).
struct GuardRegions {
  std::string role;                      // "input", "output", "in-place tensor" or "scratch buffer"
  std::string name;                      // its manifest name, or the name given to alloc
  int64_t elements;                      // of the payload
  uint32_t word;                         // the marker the guards were filled with
  std::vector<std::byte> before, after;  // guard_elements * element_bytes bytes each (kGuardBytes by default)
  // A backend whose buffers differ from the rule above sets these (bk_tt):
  size_t element_bytes = kElementBytes;    // 4, or 2 for 16-bit elements (word holds a guard_word16)
  size_t guard_elements = kGuardElements;  // of each region, kGuardElements or more
  int64_t stored_elements = 0;             // the payload's elements as stored, padding included; 0: elements
};

// Empty when both regions hold only the marker; otherwise the problem in one line, e.g. "the guard after the end of
// output 'out' (1000 elements) changed, a write out of range (of this buffer, or a far one of a neighbouring buffer):
// index 1000 holds 0x00000000, not the marker
// 0x7fc5a001; 1 of its 4096 elements changed". The index is the tensor's, negative before its start; of the changed
// elements of a guard it names the one nearest the payload. With stored_elements set to another count, the payload is
// named as "(1000 elements, stored as 1024)", and the index is the stored payload's (the guard after the end starts
// at 1024).
// Markers and elements of 2 bytes are printed with 4 hex digits. A region of the wrong size, an element size other
// than 2 or 4 and regions shorter than kGuardElements are an Error.
std::string guard_problem(const GuardRegions& regions);

}  // namespace bk
