// The Tenstorrent device of one bk_tt command, through the pinned TT-Metalium's Mesh API only: the unit mesh of device
// 0 (the machine's one card), opened when constructed and closed again before the command returns, on every path.
//
// The runtime itself is set up when the first device is opened (MetalContext, tt_metal/impl/context/metal_context.cpp
// at the pinned commit): it reads its options from the environment then (TT_METAL_*: the launcher has set them, op.h),
// starts the user mode driver and MPI, and keeps them until the process ends, when its exit handlers tear them down;
// closing the mesh device closes what this command opened on the card.
#pragma once

#include <exception>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <tt-metalium/mesh_device.hpp>

namespace bk::tt {

class Device {
 public:
  // Opens device 0. Throws Error naming why it could not, the TT runtime's own message included.
  Device();
  ~Device();  // closes it, if close() has not, and swallows an error of closing (an exception is under way)
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  ::tt::tt_metal::distributed::MeshDevice& mesh() { return *mesh_; }

  // Closes the device; throws Error when the runtime reports that closing failed. Called before the outputs are
  // written, so that a failure to close ends the command with exit 1.
  void close();

 private:
  std::shared_ptr<::tt::tt_metal::distributed::MeshDevice> mesh_;
};

// What the TT runtime's compilers say while it builds (the firmware as the device opens, the kernels of a run's
// programs before its first launch): the runtime prints it to std::cerr (tt_metal/jit_build/build.cpp at the pinned
// commit), with the machine's paths, unless caught. Constructed, it catches std::cerr; save() stops and appends what
// was caught to compile.log, in the logs directory of the command (TT_METAL_LOGS_PATH: a run's goes to
// <out>/tt_profiler/logs when the run ends well) when the build succeeded, else in the runtime's own (TT_LOGGER_FILE's,
// out/bk_tt_runtime/logs), and returns that file's path (empty when nothing was caught), for an error message to name.
class CompilerOutput {
 public:
  CompilerOutput();
  ~CompilerOutput();  // stops catching, if save() has not
  CompilerOutput(const CompilerOutput&) = delete;
  CompilerOutput& operator=(const CompilerOutput&) = delete;
  std::string save(bool built);

 private:
  std::ostringstream caught_;
  std::streambuf* stderr_buffer_;
};

// The info command's facts of the open device (CONTEXT §7): key: value lines, nothing that identifies the card (no
// serial number, no PCI address).
void write_info(Device& device, std::ostream& out);

// The message of an exception of the TT runtime on one line: for its TT_THROW and TT_FATAL, the part after "info:"
// (without the source path and the backtrace that follow), else the first line.
std::string tt_message(const std::exception& error);

}  // namespace bk::tt
