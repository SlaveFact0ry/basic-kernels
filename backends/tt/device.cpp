#include "device.h"

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string_view>
#include <tt-metalium/core_coord.hpp>

#include "bk/error.h"

namespace bk::tt {
namespace {

std::string grid_text(const ::tt::tt_metal::CoreCoord& grid) {
  return std::to_string(grid.x) + "x" + std::to_string(grid.y);
}

}  // namespace

std::string tt_message(const std::exception& error) {
  const std::string_view text = error.what();
  std::string_view message = text.substr(0, text.find('\n'));
  if (const size_t info = text.find("\ninfo:\n"); info != std::string_view::npos) {
    message = text.substr(info + 7);
    message = message.substr(0, message.find("\nbacktrace:"));
  }
  std::string line;
  for (const char c : message) line += c == '\n' ? ' ' : c;
  while (!line.empty() && line.back() == ' ') line.pop_back();
  return line;
}

CompilerOutput::CompilerOutput() : stderr_buffer_(std::cerr.rdbuf(caught_.rdbuf())) {}

CompilerOutput::~CompilerOutput() {
  if (stderr_buffer_ != nullptr) std::cerr.rdbuf(stderr_buffer_);
}

std::string CompilerOutput::stop() {
  if (stderr_buffer_ != nullptr) std::cerr.rdbuf(stderr_buffer_);
  stderr_buffer_ = nullptr;
  return caught_.str();
}

void CompilerOutput::save() {
  const std::string text = stop();
  const char* logs = std::getenv("TT_METAL_LOGS_PATH");
  if (text.empty() || logs == nullptr) return;
  std::error_code status;
  std::filesystem::create_directories(logs, status);
  std::ofstream(std::filesystem::path(logs) / "compile.log", std::ios::app) << text;
}

std::string CompilerOutput::failed(const std::exception& error, const std::string& what,
                                   const std::filesystem::path& sources) {
  const std::string caught = stop();
  const std::string message = error.what();
  std::string line = what;
  // The first line "<file>:<line>:<column>: error: <message>" (GCC's form) of the compiler's messages.
  static const std::regex diagnostic(R"(^(\S+?):(\d+):(?:\d+:)? (?:fatal )?error: (.*)$)");
  static const std::regex kernel(R"(Failed to generate binaries for (\S+))");
  std::smatch found;
  std::istringstream lines(message);
  for (std::string text; std::getline(lines, text);) {
    if (!std::regex_search(text, found, diagnostic)) continue;
    const std::filesystem::path file = found[1].str();
    const std::filesystem::path shown =
        !sources.empty() && file.lexically_relative(sources).native().rfind("..", 0) != 0 && file.is_absolute()
            ? file.lexically_relative(sources)
            : file.filename();
    line += ": " + shown.string() + ":" + found[2].str() + ": error: " + found[3].str();
    break;
  }
  if (line == what && std::regex_search(message, found, kernel)) line += " (kernel " + found[1].str() + ")";
  if (const char* logger = std::getenv("TT_LOGGER_FILE"); logger != nullptr) {
    const std::filesystem::path directory = std::filesystem::path(logger).parent_path();
    std::error_code status;
    std::filesystem::create_directories(directory, status);
    const std::filesystem::path file = directory / "compile.log";
    std::ofstream(file, std::ios::trunc) << caught << message << "\n";
    line += " (the compilers' messages: " + file.string() + ")";
  }
  return line;
}

Device::Device() {
  CompilerOutput compilers;  // the firmware, built as the device opens when the cache lacks it
  try {
    mesh_ = ::tt::tt_metal::distributed::MeshDevice::create_unit_mesh(0);
  } catch (const std::exception& error) {
    if (std::string_view(error.what()).find("build failed") != std::string_view::npos) {
      throw Error("cannot open the Tenstorrent device 0: " + compilers.failed(error, "its firmware did not build"));
    }
    compilers.stop();
    throw Error("cannot open the Tenstorrent device 0: " + tt_message(error));
  }
  compilers.save();
}

Device::~Device() {
  try {
    close();
  } catch (...) {  // the error that is under way is the one to report
  }
}

void Device::close() {
  if (!mesh_) return;
  const std::shared_ptr<::tt::tt_metal::distributed::MeshDevice> mesh = std::move(mesh_);
  bool closed = false;
  try {
    closed = mesh->close();
  } catch (const std::exception& error) {
    throw Error("closing the Tenstorrent device failed: " + tt_message(error));
  }
  if (!closed) throw Error("closing the Tenstorrent device failed");
}

void write_info(Device& device, std::ostream& out) {
  auto& mesh = device.mesh();
  out << "device_index: 0\n"
      << "arch: " << ::tt::arch_to_str(mesh.arch()) << "\n"
      << "aiclk_mhz: " << mesh.get_clock_rate_mhz() << "\n"
      << "grid_size: " << grid_text(mesh.grid_size()) << "\n"
      << "compute_grid_size: " << grid_text(mesh.compute_with_storage_grid_size()) << "\n"
      << "dram_channels: " << mesh.num_dram_channels() << "\n"
      << "dram_size_per_channel: " << mesh.dram_size_per_channel() << "\n"
      << "l1_size_per_core: " << mesh.l1_size_per_core() << "\n";
}

}  // namespace bk::tt
