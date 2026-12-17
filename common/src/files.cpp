#include "files.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "bk/error.h"

namespace bk {
namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
  throw Error(path.string() + ": " + reason);
}

}  // namespace

File open_regular_file(const std::filesystem::path& path, uintmax_t& size) {
  // O_NONBLOCK: opening a FIFO without a writer returns at once instead of waiting; on a regular file it changes
  // nothing.
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (descriptor < 0) fail(path, errno == ENOENT ? "missing" : std::strerror(errno));
  struct stat info {};
  if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode)) {
    const int error = errno;
    ::close(descriptor);
    if (S_ISDIR(info.st_mode)) fail(path, std::strerror(EISDIR));
    fail(path, info.st_mode != 0 ? "not a regular file" : std::strerror(error));
  }
  File file(::fdopen(descriptor, "rb"));
  if (!file) {
    const int error = errno;
    ::close(descriptor);
    fail(path, std::strerror(error));
  }
  size = static_cast<uintmax_t>(info.st_size);
  return file;
}

std::string read_file(const std::filesystem::path& path, uintmax_t max_bytes) {
  uintmax_t size = 0;
  const File file = open_regular_file(path, size);
  if (size > max_bytes) {
    fail(path, std::to_string(size) + " bytes, more than the limit of " + std::to_string(max_bytes));
  }
  std::string bytes(static_cast<size_t>(size), '\0');
  if (std::fread(bytes.data(), 1, bytes.size(), file.get()) != bytes.size()) {
    fail(path, std::ferror(file.get()) ? std::strerror(errno) : "shorter than its size when read");
  }
  return bytes;
}

void write_file(const std::filesystem::path& path, std::initializer_list<std::string_view> pieces) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) fail(path, std::strerror(errno));
  bool written = true;
  int write_error = 0;
  for (const std::string_view piece : pieces) {
    if (written && std::fwrite(piece.data(), 1, piece.size(), file) != piece.size()) {
      written = false;
      write_error = errno;
    }
  }
  if (std::fclose(file) != 0 || !written) fail(path, std::strerror(written ? errno : write_error));
}

void remove_file_if_present(const std::filesystem::path& path) {
  if (::unlink(path.c_str()) != 0 && errno != ENOENT) fail(path, std::strerror(errno));
}

}  // namespace bk
