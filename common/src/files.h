// File access with every failure an Error that names the path, private to common/src/.
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>

namespace bk {

struct CloseFile {
  void operator()(std::FILE* file) const { std::fclose(file); }
};
using File = std::unique_ptr<std::FILE, CloseFile>;

// path opened for reading, which must be a regular file (a symbolic link is followed): an Error "<path>: missing"
// when it does not exist, "<path>: Is a directory", "<path>: not a regular file" for a FIFO, a device or a socket,
// "<path>: <reason>" for any other failure. The file is opened without blocking and checked before anything is
// read, so that a FIFO without a writer or a device cannot make the runner wait or read without end. size is set
// to the file's size.
File open_regular_file(const std::filesystem::path& path, uintmax_t& size);

// The whole of a regular file (open_regular_file), refused when it is larger than max_bytes.
std::string read_file(const std::filesystem::path& path, uintmax_t max_bytes);

// Creates or replaces path with the pieces, one after the other.
void write_file(const std::filesystem::path& path, std::initializer_list<std::string_view> pieces);

// Removes path, a file or a symbolic link, if it is there, as unlink(2) does: a directory is an Error, and so is a
// path whose parent is not a directory.
void remove_file_if_present(const std::filesystem::path& path);

}  // namespace bk
