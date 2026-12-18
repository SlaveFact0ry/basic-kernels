// The layout of a case's tensors on the Tenstorrent device (backends/tt/op.h, View): the host side of it, without a
// device. A tensor is cut into 32x32 tiles of its device format, its padding elements set to its padding value; its
// tiles are written to the device in order, one page per tile, and read back the same way.
//
// The matrices. A tensor of rank 1, length N, is the matrix (ceil(N / 32), 32), filled row by row (element i at row
// i / 32, column i % 32). A tensor of rank 2 or more is, with View::LastTwo, the batch of matrices of its last two
// dimensions (the leading ones count the matrices, in C order) and, with View::Flat, the one matrix (product of the
// leading dimensions) x (last dimension). Each matrix's rows and columns are padded up to multiples of 32.
//
// The tiles, as the pinned TT-Metalium's tilize lays them out (convert_layout to TensorLayoutType::TILED_NFACES with
// the default 32x32 tile and 16x16 faces, tt_metal/impl/data_format/tilize_utils.cpp): the matrices one after
// another; within a matrix its tiles row by row (tile (R, C) is tile R * (padded columns / 32) + C); within a tile its
// four 16x16 faces in the order top left, top right, bottom left, bottom right; within a face its 16 rows, each of 16
// elements. So element (r, c) of a matrix lies in tile (r / 32, c / 32) at the position
//   (r % 32 / 16) * 512 + (c % 32 / 16) * 256 + (r % 16) * 16 + (c % 16)
// of its 1024.
//
// The formats. Float32: the float32 bits (4096 bytes a tile). Float16_b: the upper 16 bits of the float32 (2048 bytes a
// tile), taken only from a value whose lower 16 bits are 0, a value bfloat16 represents exactly; any other value is an
// error naming the tensor and its first such element: bk_tt rounds nothing (the harness gives a Float16_b tensor exact
// values), and moving the bits is then the exact conversion, both ways. Int32: the int32 bits (4096 bytes a tile), of
// an int32 tensor only. A value read back is the float32 (bfloat16 widened exactly) or the int32 of its element.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "bk/tensor.h"
#include "op.h"

namespace bk::tt {

// Where the elements of one tensor lie on the device.
class TensorLayout {
 public:
  // A tensor of shape (rank 1 or more) in view, of format (Float32, Float16_b or Int32). Throws Error for another
  // format, and for a padded tensor of more than kMaxPaddedElements.
  TensorLayout(Shape shape, View view, DataFormat format);

  const Shape& shape() const { return shape_; }
  View view() const { return view_; }
  DataFormat format() const { return format_; }

  int64_t matrices() const { return matrices_; }  // the number of matrices (1 but for LastTwo of rank 3 or more)
  int64_t rows() const { return rows_; }          // of one matrix, before padding
  int64_t columns() const { return columns_; }
  int64_t padded_rows() const { return padded_rows_; }  // multiples of 32
  int64_t padded_columns() const { return padded_columns_; }

  // The shape the device holds: LastTwo of rank 2 or more, the leading dimensions with the last two padded; Flat, and
  // rank 1, (padded rows, padded columns).
  Shape padded_shape() const;

  int64_t num_tiles() const { return matrices_ * (padded_rows_ / kTile) * (padded_columns_ / kTile); }
  size_t tile_bytes() const;     // tt::tile_size of the format: 4096, 2048, 4096
  size_t element_bytes() const;  // 4, 2, 4
  size_t bytes() const { return static_cast<size_t>(num_tiles()) * tile_bytes(); }

  // The element index within the tiled bytes (bytes / element_bytes elements) of the element of the tensor at the
  // C-order index flat.
  int64_t tiled_index(int64_t flat) const;

  static constexpr int64_t kTile = 32;
  static constexpr int64_t kMaxPaddedElements = int64_t{1} << 34;  // 64 GiB of Float32: beyond any device's DRAM

 private:
  Shape shape_;
  View view_;
  DataFormat format_;
  int64_t matrices_ = 0, rows_ = 0, columns_ = 0, padded_rows_ = 0, padded_columns_ = 0;
};

// The device bytes of tensor (float32 for Float32 and Float16_b, int32 for Int32): its tiles, every padding element
// set to padding, which must be exact in the format (op.h, VariantInfo::padding). Throws Error, naming name, for a
// dtype that does not fit the format, a padding value that is not exact in it, and, for Float16_b, the first element
// that is not exact in bfloat16 (its index, flat index and bits).
std::vector<std::byte> tilize(const HostTensor& tensor, const TensorLayout& layout, double padding,
                              std::string_view name);

// The tensor whose device bytes are tiles (layout.bytes() of them): the padding left out, float32 for Float32 and
// Float16_b (each bfloat16 widened exactly), int32 for Int32.
HostTensor untilize(std::span<const std::byte> tiles, const TensorLayout& layout);

}  // namespace bk::tt
