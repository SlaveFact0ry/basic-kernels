#include "bk/error.h"
#include "op.h"

namespace bk::cuda {
namespace {

[[noreturn]] void wrong_type(const std::string& name, Dtype dtype, std::string_view asked) {
  throw Error("tensor " + quote(name) + " is " + std::string(dtype_name(dtype)) + ", not " + std::string(asked));
}

}  // namespace

const float* Tensor::f32() const {
  if (dtype_ != Dtype::F32) wrong_type(name_, dtype_, "float32");
  return static_cast<const float*>(data_);
}

float* Tensor::f32() {
  if (dtype_ != Dtype::F32) wrong_type(name_, dtype_, "float32");
  return static_cast<float*>(data_);
}

const int32_t* Tensor::i32() const {
  if (dtype_ != Dtype::I32) wrong_type(name_, dtype_, "int32");
  return static_cast<const int32_t*>(data_);
}

int32_t* Tensor::i32() {
  if (dtype_ != Dtype::I32) wrong_type(name_, dtype_, "int32");
  return static_cast<int32_t*>(data_);
}

}  // namespace bk::cuda
