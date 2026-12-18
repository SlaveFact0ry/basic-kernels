// The layout check (backends/tt/layout.h), without a device; started through its launcher bk_tt_layout_check, since
// it links TT-Metalium for the two comparisons with the pinned commit's own functions.
//
//   bk_tt_layout_check jobs <file>       runs the jobs of file, one per line, words separated by spaces:
//       tilize <in.npy> <dtype> <shape> <view> <format> <padding> <name> <out>
//           reads in.npy (dtype float32 or int32, shape d0,d1,...), writes its device bytes (tilize) to out and prints
//           "<out> tiles <num_tiles> padded <p0,p1,...> tile_bytes <bytes>"
//       untilize <in> <shape> <view> <format> <out>
//           reads device bytes, writes the tensor's bytes (float32 or int32, C order, no header) to out
//     with view last_two or flat, format Float32, Float16_b or Int32, padding a number, inf or -inf.
//   bk_tt_layout_check bf16             every bfloat16 bit pattern but the NaNs, as the float32 it widens to: the
//       bits that tilize takes (the upper 16) equal what TT-Metalium's bfloat16 constructor (round to nearest even)
//       and bfloat16::truncate give, and both widen back to the same float32
//   bk_tt_layout_check tiles            tilize of matrices whose sides are multiples of 32 (no padding) equals
//       TT-Metalium's convert_layout to TILED_NFACES, for both views, Float32 and Float16_b and Int32
//
// Exit 0, or 1 with "bk_tt_layout_check: error: <reason>" as the last line of stderr.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <vector>

#include "bk/error.h"
#include "bk/npy_io.h"
#include "launch.h"
#include "layout.h"

namespace {

using bk::Error;
using bk::Shape;
using bk::tt::DataFormat;
using bk::tt::TensorLayout;
using bk::tt::View;

Shape parse_shape(const std::string& text) {
  Shape shape;
  std::stringstream items(text);
  std::string item;
  while (std::getline(items, item, ',')) shape.push_back(std::stoll(item));
  if (shape.empty()) throw Error("shape '" + text + "' is empty");
  return shape;
}

View parse_view(const std::string& text) {
  if (text == "last_two") return View::LastTwo;
  if (text == "flat") return View::Flat;
  throw Error("view '" + text + "' is not last_two or flat");
}

DataFormat parse_format(const std::string& text) {
  if (text == "Float32") return DataFormat::Float32;
  if (text == "Float16_b") return DataFormat::Float16_b;
  if (text == "Int32") return DataFormat::Int32;
  throw Error("format '" + text + "' is not Float32, Float16_b or Int32");
}

std::string shape_list(const Shape& shape) {
  std::string text;
  for (const int64_t d : shape) text += (text.empty() ? "" : ",") + std::to_string(d);
  return text;
}

void write_bytes(const std::string& path, const void* data, size_t size) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  if (!file) throw Error(path + ": cannot write");
}

std::vector<std::byte> read_bytes(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw Error(path + ": cannot read");
  std::vector<char> chars((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(chars.size());
  std::memcpy(bytes.data(), chars.data(), chars.size());
  return bytes;
}

void run_jobs(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw Error(path + ": cannot read");
  std::string line;
  for (int number = 1; std::getline(file, line); ++number) {
    std::stringstream words(line);
    std::string verb;
    words >> verb;
    if (verb == "tilize") {
      std::string in, dtype, shape, view, format, padding, name, out;
      words >> in >> dtype >> shape >> view >> format >> padding >> name >> out;
      const TensorLayout layout(parse_shape(shape), parse_view(view), parse_format(format));
      const bk::HostTensor tensor =
          bk::read_npy(in, dtype == "int32" ? bk::Dtype::I32 : bk::Dtype::F32, parse_shape(shape));
      const std::vector<std::byte> tiles = bk::tt::tilize(tensor, layout, std::strtod(padding.c_str(), nullptr), name);
      write_bytes(out, tiles.data(), tiles.size());
      std::cout << out << " tiles " << layout.num_tiles() << " padded " << shape_list(layout.padded_shape())
                << " tile_bytes " << layout.tile_bytes() << "\n";
    } else if (verb == "untilize") {
      std::string in, shape, view, format, out;
      words >> in >> shape >> view >> format >> out;
      const TensorLayout layout(parse_shape(shape), parse_view(view), parse_format(format));
      const std::vector<std::byte> tiles = read_bytes(in);
      const bk::HostTensor tensor = bk::tt::untilize(tiles, layout);
      write_bytes(out, tensor.data.data(), tensor.data.size());
    } else if (!verb.empty()) {
      throw Error(path + ":" + std::to_string(number) + ": '" + verb + "' is not tilize or untilize");
    }
  }
}

// Every bfloat16 bit pattern but the NaNs (exponent all ones, mantissa not zero; TT-Metalium's constructor turns any
// NaN into 0x7fc0, and the cases hold none).
void bf16_agreement() {
  int compared = 0, nans = 0;
  for (uint32_t pattern = 0; pattern <= 0xFFFFu; ++pattern) {
    const float value = std::bit_cast<float>(pattern << 16);
    if (std::isnan(value)) {
      ++nans;
      continue;
    }
    const bfloat16 rounded(value);
    const bfloat16 truncated = bfloat16::truncate(value);
    if (std::bit_cast<uint16_t>(rounded) != pattern || std::bit_cast<uint16_t>(truncated) != pattern ||
        std::bit_cast<uint32_t>(static_cast<float>(rounded)) != pattern << 16) {
      throw Error("bfloat16 pattern " + std::to_string(pattern) + " does not survive TT-Metalium's conversions");
    }
    ++compared;
  }
  std::cout << "bf16: " << compared << " patterns agree (round to nearest even, truncate, widen); " << nans
            << " NaN patterns left out\n";
}

// tilize of matrices without padding against convert_layout (LIN_ROW_MAJOR -> TILED_NFACES), per format.
void tile_agreement() {
  std::mt19937 random(7);
  int compared = 0;
  const std::vector<Shape> shapes = {{32, 32}, {64, 96}, {3, 64, 32}, {2, 2, 32, 64}, {1024}};
  for (const Shape& shape : shapes) {
    for (const View view : {View::LastTwo, View::Flat}) {
      for (const DataFormat format : {DataFormat::Float32, DataFormat::Float16_b, DataFormat::Int32}) {
        const TensorLayout layout(shape, view, format);
        const int64_t count = bk::element_count(shape);
        bk::HostTensor tensor{format == DataFormat::Int32 ? bk::Dtype::I32 : bk::Dtype::F32, shape, {}};
        tensor.data.resize(static_cast<size_t>(count) * bk::kElementBytes);
        std::vector<uint32_t> bits(static_cast<size_t>(count));
        for (uint32_t& word : bits) word = format == DataFormat::Float16_b ? random() & 0xFFFF0000u : random();
        std::memcpy(tensor.data.data(), bits.data(), tensor.data.size());
        const std::vector<std::byte> ours = bk::tt::tilize(tensor, layout, 0, "tensor");
        // convert_layout takes the matrix (rows of all matrices, columns): the matrices one after another.
        const PhysicalSize size{static_cast<uint32_t>(layout.rows()), static_cast<uint32_t>(layout.columns())};
        std::vector<std::byte> theirs;
        if (format == DataFormat::Float16_b) {
          std::vector<uint16_t> halves(bits.size());
          for (size_t i = 0; i < bits.size(); ++i) halves[i] = static_cast<uint16_t>(bits[i] >> 16);
          const std::vector<uint16_t> tiled =
              convert_layout<uint16_t>(halves, size, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES);
          theirs.resize(tiled.size() * 2);
          std::memcpy(theirs.data(), tiled.data(), theirs.size());
        } else {
          const std::vector<uint32_t> tiled =
              convert_layout<uint32_t>(bits, size, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES);
          theirs.resize(tiled.size() * 4);
          std::memcpy(theirs.data(), tiled.data(), theirs.size());
        }
        if (ours != theirs) {
          throw Error("tilize of shape " + shape_list(shape) + " (" + std::string(bk::tt::view_name(view)) + ", " +
                      bk::tt::format_name(format) + ") differs from TT-Metalium's convert_layout");
        }
        ++compared;
      }
    }
  }
  std::cout << "tiles: " << compared << " tensors tilized as TT-Metalium's convert_layout tilizes them\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (std::getenv(bk::tt::kLaunchedVariable) == nullptr) {
    std::cerr << "bk_tt_layout_check: error: start it through its launcher, which sets the environment the TT "
                 "library reads when it loads"
              << std::endl;
    return 1;
  }
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "jobs" && argc == 3) {
      run_jobs(argv[2]);
    } else if (mode == "bf16" && argc == 2) {
      bf16_agreement();
    } else if (mode == "tiles" && argc == 2) {
      tile_agreement();
    } else {
      throw Error("usage: bk_tt_layout_check jobs <file> | bf16 | tiles");
    }
  } catch (const std::exception& error) {
    std::cout << std::flush;
    std::cerr << "bk_tt_layout_check: error: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
