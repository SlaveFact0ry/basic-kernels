#include "device.h"

#include <cstddef>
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

Device::Device() {
  try {
    mesh_ = ::tt::tt_metal::distributed::MeshDevice::create_unit_mesh(0);
  } catch (const Error&) {
    throw;
  } catch (const std::exception& error) {
    throw Error("cannot open the Tenstorrent device 0: " + tt_message(error));
  }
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
