#include "bk/tensor.h"

namespace bk {

std::string_view dtype_name(Dtype dtype) { return dtype == Dtype::F32 ? "float32" : "int32"; }

std::string_view npy_descr(Dtype dtype) { return dtype == Dtype::F32 ? "<f4" : "<i4"; }

int64_t element_count(const Shape& shape) {
  // A dimension of 0 first: the product of the others may exceed int64 (each is checked on its own).
  for (const int64_t dimension : shape) {
    if (dimension == 0) return 0;
  }
  int64_t count = 1;
  for (const int64_t dimension : shape) count *= dimension;
  return count;
}

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) text += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}

}  // namespace bk
