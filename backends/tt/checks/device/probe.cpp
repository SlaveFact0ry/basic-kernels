// The data movement kernel of bk_tt's check variants (../iteration_variants.cpp): it runs a list of operations that
// its runtime arguments give, on the tiles of the run's buffers, one 32x32 tile of 4-byte elements (Float32 or Int32,
// 4096 bytes) at a time, through two tiles of L1 (circular buffer c_0). Written for basic-kernels, not derived.
//
// Runtime arguments: the number of buffers B, then their addresses (Tensor::address, the first tile), the AI clock
// in MHz (the wall clock's rate, for SPIN), the number of operations, then 9 words per operation: its code, a
// condition on the launch count (0 always, 1 launch == value, 2 launch >= value), the condition's value and 6
// operands. A buffer is named by its index; a page by its index from the first tile, as a uint32 (a page before the
// first wraps around, as the address generators' page index does); an element by its position in the tile (layout.h).
// Arithmetic is the RISC-V's float32 (soft float), one rounding per operation, as NumPy's float32.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t kPageBytes = 4096;
constexpr uint32_t kElements = kPageBytes / 4;

enum Code : uint32_t {
  kCount = 0,   // a: the counter buffer; its element 0 of page 0 counts the launches (the launch count from here on)
  kCopy = 1,    // a -> b, c pages; d: 0 as they are, 1 the absolute value of each element
  kFill = 2,    // a, b pages; c: the bits of every element, or with d = 1 the launch count as a float32
  kSet = 3,     // a, page b, elements c to c + d - 1: the bits e
  kPull = 4,    // the element of a, page b, position c into d, page e, position f
  kSign = 5,    // a, page b, element c: d = 1 sets the sign bit (-|x|), 0 clears it (|x|)
  kAddOne = 6,  // a, page b, element c: plus 1
  kAccumulate = 7,  // b += a, c pages, element by element
  kSpin = 8,        // the wall clock: until a nanoseconds have passed
  kScale = 9,       // b = (the float32 of bits d) * a, c pages
  kAxpy = 10,       // b = (the float32 of bits d) * a + b, c pages (two roundings)
  kNeighbor = 11,   // b = a, c pages, each element from its tile's element one row down and one column right,
                    // both wrapping within the tile (32 x 32 elements in four 16 x 16 faces, layout.h)
};

// The position in its tile of element (row, column) of the tile (layout.h).
uint32_t in_tile(uint32_t row, uint32_t column) {
  return (row / 16) * 512 + (column / 16) * 256 + (row % 16) * 16 + (column % 16);
}

float as_float(uint32_t bits) { return __builtin_bit_cast(float, bits); }
uint32_t as_bits(float value) { return __builtin_bit_cast(uint32_t, value); }

}  // namespace

void kernel_main() {
  uint32_t arg = 0;
  const uint32_t buffers = get_arg_val<uint32_t>(arg++);
  uint32_t address[8];
  for (uint32_t i = 0; i < buffers && i < 8; i++) address[i] = get_arg_val<uint32_t>(arg++);
  const uint32_t aiclk_mhz = get_arg_val<uint32_t>(arg++);
  const uint32_t operations = get_arg_val<uint32_t>(arg++);

  volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tt::CBIndex::c_0));
  volatile tt_l1_ptr uint32_t* other = tile + kElements;
  const uint32_t tile_l1 = get_write_ptr(tt::CBIndex::c_0);
  const uint32_t other_l1 = tile_l1 + kPageBytes;

  auto page_of = [&](uint32_t buffer, uint32_t page) {
    const InterleavedAddrGen<true> pages = {.bank_base_address = address[buffer], .page_size = kPageBytes};
    return pages.get_noc_addr(page);
  };
  auto read = [&](uint32_t buffer, uint32_t page, uint32_t l1) {
    noc_async_read(page_of(buffer, page), l1, kPageBytes);
    noc_async_read_barrier();
  };
  auto write = [&](uint32_t l1, uint32_t buffer, uint32_t page) {
    noc_async_write(l1, page_of(buffer, page), kPageBytes);
    noc_async_write_barrier();
  };

  uint32_t launch = 0;
  for (uint32_t op = 0; op < operations; op++) {
    const uint32_t code = get_arg_val<uint32_t>(arg++);
    const uint32_t condition = get_arg_val<uint32_t>(arg++);
    const uint32_t value = get_arg_val<uint32_t>(arg++);
    uint32_t o[6];
    for (uint32_t i = 0; i < 6; i++) o[i] = get_arg_val<uint32_t>(arg++);
    if ((condition == 1 && launch != value) || (condition == 2 && launch < value)) continue;
    switch (code) {
      case kCount:
        read(o[0], 0, tile_l1);
        launch = tile[0] + 1;
        tile[0] = launch;
        write(tile_l1, o[0], 0);
        break;
      case kCopy:
        for (uint32_t page = 0; page < o[2]; page++) {
          read(o[0], page, tile_l1);
          if (o[3] == 1) {
            for (uint32_t e = 0; e < kElements; e++) tile[e] = tile[e] & 0x7fffffffu;
          }
          write(tile_l1, o[1], page);
        }
        break;
      case kFill: {
        const uint32_t bits = o[3] == 1 ? as_bits(static_cast<float>(launch)) : o[2];
        for (uint32_t e = 0; e < kElements; e++) tile[e] = bits;
        for (uint32_t page = 0; page < o[1]; page++) write(tile_l1, o[0], page);
        break;
      }
      case kSet:
        read(o[0], o[1], tile_l1);
        for (uint32_t e = o[2]; e < o[2] + o[3]; e++) tile[e] = o[4];
        write(tile_l1, o[0], o[1]);
        break;
      case kPull:
        read(o[0], o[1], other_l1);
        read(o[3], o[4], tile_l1);
        tile[o[5]] = other[o[2]];
        write(tile_l1, o[3], o[4]);
        break;
      case kSign:
        read(o[0], o[1], tile_l1);
        tile[o[2]] = o[3] == 1 ? (tile[o[2]] | 0x80000000u) : (tile[o[2]] & 0x7fffffffu);
        write(tile_l1, o[0], o[1]);
        break;
      case kAddOne:
        read(o[0], o[1], tile_l1);
        tile[o[2]] = as_bits(as_float(tile[o[2]]) + 1.0f);
        write(tile_l1, o[0], o[1]);
        break;
      case kAccumulate:
        for (uint32_t page = 0; page < o[2]; page++) {
          read(o[0], page, other_l1);
          read(o[1], page, tile_l1);
          for (uint32_t e = 0; e < kElements; e++) tile[e] = as_bits(as_float(tile[e]) + as_float(other[e]));
          write(tile_l1, o[1], page);
        }
        break;
      case kSpin: {
        const uint64_t cycles = static_cast<uint64_t>(o[0]) * aiclk_mhz / 1000;
        const uint64_t start = get_timestamp();
        while (get_timestamp() - start < cycles) {
        }
        break;
      }
      case kScale:
      case kAxpy:
        for (uint32_t page = 0; page < o[2]; page++) {
          read(o[0], page, other_l1);
          if (code == kAxpy) read(o[1], page, tile_l1);
          const float a = as_float(o[3]);
          for (uint32_t e = 0; e < kElements; e++) {
            const float ax = a * as_float(other[e]);
            tile[e] = as_bits(code == kAxpy ? ax + as_float(tile[e]) : ax);
          }
          write(tile_l1, o[1], page);
        }
        break;
      case kNeighbor:
        for (uint32_t page = 0; page < o[2]; page++) {
          read(o[0], page, other_l1);
          for (uint32_t row = 0; row < 32; row++) {
            for (uint32_t column = 0; column < 32; column++) {
              tile[in_tile(row, column)] = other[in_tile((row + 1) % 32, (column + 1) % 32)];
            }
          }
          write(tile_l1, o[1], page);
        }
        break;
      default:
        break;
    }
  }
}
