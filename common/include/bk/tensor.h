// Tensors in host memory, as the cases store them and the runners write them (CONTEXT §6, §7).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bk {

// The element types of the cases: float32 for real values and every output, int32 for labels.
enum class Dtype { F32, I32 };

inline constexpr size_t kElementBytes = 4;  // both element types

std::string_view dtype_name(Dtype dtype);  // the manifest's name: "float32", "int32"
std::string_view npy_descr(Dtype dtype);   // the .npy type: "<f4", "<i4"

using Shape = std::vector<int64_t>;

int64_t element_count(const Shape& shape);
std::string shape_text(const Shape& shape);  // e.g. "[100, 10]"

// A tensor in host memory: little-endian elements in C order.
struct HostTensor {
  Dtype dtype;
  Shape shape;
  std::vector<std::byte> data;  // element_count(shape) * kElementBytes bytes
};

}  // namespace bk
