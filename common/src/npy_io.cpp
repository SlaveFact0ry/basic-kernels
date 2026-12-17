#include "bk/npy_io.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "bk/error.h"
#include "cnpy.h"
#include "files.h"

namespace bk {
namespace {

constexpr std::string_view kMagic = "\x93NUMPY";
constexpr size_t kPreambleBytes = 10;  // the magic string, the version (2 bytes), the header's length (uint16 LE)
// cnpy reads the header with fgets into a 256-byte buffer, after the preamble and the header's first byte: a longer
// header, or one with a newline before its end, would make it read the data from another offset than the check
// below. numpy writes a header of 118 bytes for every shape of the cases.
constexpr size_t kMaxHeaderBytes = 256;

struct Header {
  std::string descr;
  bool fortran_order = false;
  Shape shape;
};

// Why a header is not one of an .npy file.
struct NotNpy {
  std::string reason;
};

// The header: a Python dict literal of exactly descr, fortran_order and shape, as numpy writes it,
//   {'descr': '<f4', 'fortran_order': False, 'shape': (100, 10), }
// padded with spaces and ended by its only newline. Strings without escapes, in either quotes; the shape a tuple of
// non-negative integers ("(5,)" for rank 1; "(5)" is an integer in Python, not a tuple).
class HeaderParser {
 public:
  explicit HeaderParser(std::string_view text) : text_(text) {}

  Header parse() {
    if (text_.empty() || text_.find('\n') != text_.size() - 1) fail("the header is not one line");
    Header header;
    bool descr = false, fortran_order = false, shape = false;
    skip_space();
    expect('{');
    while (true) {
      skip_space();
      if (consume('}')) break;
      const std::string key = string();
      skip_space();
      expect(':');
      skip_space();
      if (key == "descr" && !descr) {
        header.descr = string();
        descr = true;
      } else if (key == "fortran_order" && !fortran_order) {
        header.fortran_order = boolean();
        fortran_order = true;
      } else if (key == "shape" && !shape) {
        header.shape = tuple();
        shape = true;
      } else {
        fail("key " + quote(key) + " unexpected or repeated");
      }
      skip_space();
      if (consume('}')) break;
      expect(',');
    }
    skip_space();
    if (pos_ != text_.size()) fail("text after the dict");
    if (!descr || !fortran_order || !shape) fail("the header lacks descr, fortran_order or shape");
    return header;
  }

 private:
  [[noreturn]] static void fail(const std::string& reason) { throw NotNpy{reason}; }

  void skip_space() {
    while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n')) ++pos_;
  }

  bool consume(char c) {
    if (pos_ >= text_.size() || text_[pos_] != c) return false;
    ++pos_;
    return true;
  }

  void expect(char c) {
    if (!consume(c)) fail(std::string("expected '") + c + "' in the header");
  }

  std::string string() {
    if (pos_ >= text_.size() || (text_[pos_] != '\'' && text_[pos_] != '"')) fail("expected a string in the header");
    const char quote_mark = text_[pos_++];
    const size_t end = text_.find(quote_mark, pos_);
    if (end == std::string_view::npos) fail("unterminated string in the header");
    const std::string_view value = text_.substr(pos_, end - pos_);
    if (value.find('\\') != std::string_view::npos) fail("an escape in a string of the header");
    pos_ = end + 1;
    return std::string(value);
  }

  bool boolean() {
    if (text_.substr(pos_, 4) == "True") {
      pos_ += 4;
      return true;
    }
    if (text_.substr(pos_, 5) == "False") {
      pos_ += 5;
      return false;
    }
    fail("fortran_order is not True or False");
  }

  Shape tuple() {
    expect('(');
    Shape shape;
    bool comma = false;
    skip_space();
    while (!consume(')')) {
      const size_t start = pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
      const std::string_view digits = text_.substr(start, pos_ - start);
      if (digits.empty() || (digits.size() > 1 && digits.front() == '0') || digits.size() > 18) {
        fail("the shape is not a tuple of non-negative integers");
      }
      shape.push_back(std::stoll(std::string(digits)));
      skip_space();
      comma = consume(',');
      skip_space();
      if (!comma && !(pos_ < text_.size() && text_[pos_] == ')')) fail("expected ',' or ')' in the shape");
    }
    if (shape.size() == 1 && !comma) fail("the shape is not a tuple");
    return shape;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

}  // namespace

HostTensor read_npy(const std::filesystem::path& path, Dtype dtype, const Shape& shape) {
  const std::string where = path.string();
  const auto fail = [&where](const std::string& reason) { throw Error(where + ": " + reason); };

  uintmax_t size = 0;
  const File file = open_regular_file(path, size);
  unsigned char preamble[kPreambleBytes];
  const size_t read = std::fread(preamble, 1, kPreambleBytes, file.get());
  if (read < kMagic.size() || std::memcmp(preamble, kMagic.data(), kMagic.size()) != 0) {
    fail("not an .npy file (it does not start with the .npy magic string)");
  }
  if (read < kPreambleBytes) fail("not an .npy file (it ends in its preamble)");
  if (preamble[6] != 1 || preamble[7] != 0) {
    fail(".npy format " + std::to_string(preamble[6]) + "." + std::to_string(preamble[7]) + "; the runners read 1.0");
  }
  const size_t header_bytes = preamble[8] | (static_cast<size_t>(preamble[9]) << 8);
  std::string text(header_bytes, '\0');
  if (std::fread(text.data(), 1, header_bytes, file.get()) != header_bytes) {
    fail("not an .npy file (it ends in its header)");
  }
  Header header;
  try {
    header = HeaderParser(text).parse();
  } catch (const NotNpy& not_npy) {
    fail("not an .npy file (" + not_npy.reason + ")");
  }
  if (header.shape != shape) {
    fail("shape " + shape_text(header.shape) + " in the file, " + shape_text(shape) + " in the manifest");
  }
  if (header.descr != npy_descr(dtype)) {
    fail("dtype " + quote(header.descr) + " in the file, " + std::string(npy_descr(dtype)) + " by the manifest");
  }
  if (header.fortran_order) fail("stored in Fortran order; the runners read C order");
  const uintmax_t data_bytes = static_cast<uintmax_t>(element_count(shape)) * kElementBytes;
  const uintmax_t implied = kPreambleBytes + header_bytes + data_bytes;
  if (size != implied) fail(std::to_string(size) + " bytes, the header implies " + std::to_string(implied));
  if (header_bytes > kMaxHeaderBytes) {
    fail("a header of " + std::to_string(header_bytes) + " bytes; the runners read at most " +
         std::to_string(kMaxHeaderBytes));
  }

  // cnpy parses the same header again, from the same open file, and must find what the check above found; the
  // data follows the header, read here directly into the tensor.
  std::vector<size_t> cnpy_shape;
  size_t word_size = 0;
  bool fortran_order = true;
  try {
    std::rewind(file.get());
    cnpy::parse_npy_header(file.get(), word_size, cnpy_shape, fortran_order);
  } catch (const std::exception& error) {
    fail(std::string("cnpy: ") + error.what());
  }
  const bool same_shape = std::equal(shape.begin(), shape.end(), cnpy_shape.begin(), cnpy_shape.end(),
                                     [](int64_t a, size_t b) { return static_cast<size_t>(a) == b; });
  if (!same_shape || word_size != kElementBytes || fortran_order ||
      std::ftell(file.get()) != static_cast<long>(kPreambleBytes + header_bytes)) {
    fail("cnpy reads its header otherwise than the check above");
  }
  HostTensor tensor{dtype, shape, std::vector<std::byte>(static_cast<size_t>(data_bytes))};
  if (std::fread(tensor.data.data(), 1, tensor.data.size(), file.get()) != tensor.data.size()) {
    fail("shorter than its size when read");
  }
  return tensor;
}

void write_npy_f32(const std::filesystem::path& path, const HostTensor& tensor) {
  if (tensor.dtype != Dtype::F32 || tensor.shape.empty() ||
      tensor.data.size() != static_cast<size_t>(element_count(tensor.shape)) * kElementBytes) {
    throw Error(path.string() + ": not a float32 tensor of rank 1 or more to write");
  }
  const std::vector<size_t> shape(tensor.shape.begin(), tensor.shape.end());
  const std::vector<char> header = cnpy::create_npy_header<float>(shape);
  write_file(path, {std::string_view(header.data(), header.size()),
                    std::string_view(reinterpret_cast<const char*>(tensor.data.data()), tensor.data.size())});
}

}  // namespace bk
