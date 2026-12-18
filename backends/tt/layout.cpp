#include "layout.h"

#include <bit>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#include "bk/error.h"

namespace bk::tt {
namespace {

constexpr int64_t kTile = TensorLayout::kTile;
constexpr int64_t kFace = 16;
constexpr int64_t kTileElements = kTile * kTile;

int64_t round_up(int64_t value) { return (value + kTile - 1) / kTile * kTile; }

// a * b, or an Error naming what overflows.
int64_t times(int64_t a, int64_t b) {
  int64_t product = 0;
  if (__builtin_mul_overflow(a, b, &product)) throw Error("a padded tensor of more elements than int64 counts");
  return product;
}

// The position of element (r, c) of a 32x32 tile within it: face (r / 16, c / 16), row r % 16, column c % 16.
int64_t in_tile(int64_t r, int64_t c) {
  return (r / kFace) * 2 * kFace * kFace + (c / kFace) * kFace * kFace + (r % kFace) * kFace + (c % kFace);
}

bool is_float(DataFormat format) { return format == DataFormat::Float32 || format == DataFormat::Float16_b; }

// The bits of value in format (exact_in(value, format) holds): the float32's, its upper 16 for Float16_b, the int32's.
uint32_t bits_of(double value, DataFormat format) {
  if (format == DataFormat::Int32) return static_cast<uint32_t>(static_cast<int32_t>(value));
  const uint32_t bits = std::bit_cast<uint32_t>(static_cast<float>(value));
  return format == DataFormat::Float16_b ? bits >> 16 : bits;
}

std::string index_text(const Shape& shape, int64_t flat) {
  Shape index(shape.size());
  for (size_t d = shape.size(); d-- > 0;) {
    index[d] = flat % shape[d];
    flat /= shape[d];
  }
  return shape_text(index);
}

std::string hex(uint32_t bits) {
  char text[16];
  std::snprintf(text, sizeof text, "0x%08x", bits);
  return text;
}

}  // namespace

TensorLayout::TensorLayout(Shape shape, View view, DataFormat format)
    : shape_(std::move(shape)), view_(view), format_(format) {
  if (format_ != DataFormat::Float32 && format_ != DataFormat::Float16_b && format_ != DataFormat::Int32) {
    throw Error("a device tensor's format is Float32, Float16_b or Int32, not " + format_name(format_));
  }
  if (shape_.empty()) throw Error("a device tensor has rank 1 or more");
  if (element_count(shape_) == 0) return;  // no elements, no tiles
  if (shape_.size() == 1) {
    matrices_ = 1;
    rows_ = (shape_[0] + kTile - 1) / kTile;
    columns_ = kTile;
  } else {
    int64_t leading = 1;
    for (size_t d = 0; d + 2 < shape_.size(); ++d) leading = times(leading, shape_[d]);
    const int64_t second_last = shape_[shape_.size() - 2];
    columns_ = shape_.back();
    if (view_ == View::LastTwo) {
      matrices_ = leading;
      rows_ = second_last;
    } else {
      matrices_ = 1;
      rows_ = times(leading, second_last);
    }
  }
  padded_rows_ = round_up(rows_);
  padded_columns_ = round_up(columns_);
  if (times(times(matrices_, padded_rows_), padded_columns_) > kMaxPaddedElements) {
    throw Error("a tensor of shape " + shape_text(shape_) + " is more than " + std::to_string(kMaxPaddedElements) +
                " elements once padded to tiles");
  }
}

Shape TensorLayout::padded_shape() const {
  if (view_ == View::LastTwo && shape_.size() >= 2) {
    Shape padded(shape_.begin(), shape_.end() - 2);
    padded.push_back(padded_rows_);
    padded.push_back(padded_columns_);
    return padded;
  }
  return {padded_rows_, padded_columns_};
}

size_t TensorLayout::tile_bytes() const { return ::tt::tile_size(format_); }

size_t TensorLayout::element_bytes() const { return tile_bytes() / kTileElements; }

int64_t TensorLayout::tiled_index(int64_t flat) const {
  const int64_t per_matrix = rows_ * columns_;
  const int64_t matrix = shape_.size() == 1 ? 0 : flat / per_matrix;
  const int64_t within = shape_.size() == 1 ? flat : flat % per_matrix;
  const int64_t r = within / columns_, c = within % columns_;
  const int64_t tile = (r / kTile) * (padded_columns_ / kTile) + c / kTile;
  return matrix * padded_rows_ * padded_columns_ + tile * kTileElements + in_tile(r % kTile, c % kTile);
}

std::vector<std::byte> tilize(const HostTensor& tensor, const TensorLayout& layout, double padding,
                              std::string_view name) {
  const DataFormat format = layout.format();
  const std::string what(name);
  if ((tensor.dtype == Dtype::I32) != (format == DataFormat::Int32)) {
    throw Error(what + ": a " + std::string(dtype_name(tensor.dtype)) + " tensor cannot be " + format_name(format) +
                " on the device (a float32 tensor is Float32 or Float16_b, an int32 tensor Int32)");
  }
  if (tensor.shape != layout.shape()) {
    throw Error(what + ": shape " + shape_text(tensor.shape) + ", the layout's " + shape_text(layout.shape()));
  }
  if (!exact_in(padding, format)) {
    throw Error(what + ": padding value " + padding_text(padding) + " is not exact in " + format_name(format));
  }
  const int64_t count = element_count(tensor.shape);
  if (tensor.data.size() != static_cast<size_t>(count) * kElementBytes) {
    throw Error(what + ": " + std::to_string(tensor.data.size()) + " bytes for shape " + shape_text(tensor.shape));
  }
  const auto value = [&tensor](int64_t i) {
    uint32_t bits = 0;
    std::memcpy(&bits, tensor.data.data() + i * kElementBytes, kElementBytes);
    return bits;
  };
  if (format == DataFormat::Float16_b) {
    for (int64_t i = 0; i < count; ++i) {
      if ((value(i) & 0xFFFFu) != 0) {
        throw Error(what + ": element " + index_text(tensor.shape, i) + " (flat " + std::to_string(i) + ") is " +
                    hex(value(i)) +
                    ", which bfloat16 does not represent exactly (Float16_b): bk_tt rounds nothing, so it takes the "
                    "bfloat16 values the harness rounds (a derived case)");
      }
    }
  }

  const uint32_t pad = bits_of(padding, format);
  const size_t width = layout.element_bytes();
  std::vector<std::byte> tiles(layout.bytes());
  const auto put = [&tiles, width](int64_t index, uint32_t bits) {
    if (width == 2) {
      const uint16_t half = static_cast<uint16_t>(bits);
      std::memcpy(tiles.data() + index * 2, &half, 2);
    } else {
      std::memcpy(tiles.data() + index * 4, &bits, 4);
    }
  };
  // Every padding element first, then every element of the tensor over it.
  for (int64_t i = 0, n = layout.num_tiles() * kTileElements; i < n; ++i) put(i, pad);
  for (int64_t i = 0; i < count; ++i) {
    put(layout.tiled_index(i), format == DataFormat::Float16_b ? value(i) >> 16 : value(i));
  }
  return tiles;
}

HostTensor untilize(std::span<const std::byte> tiles, const TensorLayout& layout) {
  if (tiles.size() != layout.bytes()) {
    throw Error("untilize: " + std::to_string(tiles.size()) + " bytes, a layout of " + std::to_string(layout.bytes()));
  }
  const DataFormat format = layout.format();
  HostTensor tensor{is_float(format) ? Dtype::F32 : Dtype::I32, layout.shape(), {}};
  const int64_t count = element_count(tensor.shape);
  tensor.data.resize(static_cast<size_t>(count) * kElementBytes);
  for (int64_t i = 0; i < count; ++i) {
    const int64_t index = layout.tiled_index(i);
    uint32_t bits = 0;
    if (format == DataFormat::Float16_b) {
      uint16_t half = 0;
      std::memcpy(&half, tiles.data() + index * 2, 2);
      bits = uint32_t{half} << 16;
    } else {
      std::memcpy(&bits, tiles.data() + index * 4, 4);
    }
    std::memcpy(tensor.data.data() + i * kElementBytes, &bits, kElementBytes);
  }
  return tensor;
}

}  // namespace bk::tt
