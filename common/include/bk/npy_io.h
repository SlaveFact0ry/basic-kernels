// .npy files of the cases and of the outputs: format 1.0, little-endian float32 or int32, C order (CONTEXT §6, §7).
#pragma once

#include <filesystem>

#include "bk/tensor.h"

namespace bk {

// Reads path, which must be a regular file holding an array of dtype and shape. The file is checked before cnpy
// parses its header, since cnpy itself checks next to nothing: the magic string, format 1.0, a header that is a
// dict of exactly descr, fortran_order and shape, the descr of dtype ("<f4" or "<i4"), fortran_order False, the
// shape, and a file size of exactly the header and the data. cnpy's reading of the header must then agree, and
// the data is read into the tensor. Every failure is an Error "<path>: <reason>", the fake runner's reasons.
HostTensor read_npy(const std::filesystem::path& path, Dtype dtype, const Shape& shape);

// Writes a float32 tensor of rank 1 or more to path as .npy format 1.0, C order.
void write_npy_f32(const std::filesystem::path& path, const HostTensor& tensor);

}  // namespace bk
