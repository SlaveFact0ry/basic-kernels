// The files the TT runtime writes during a run: the device profiler's (a kernel's run), and the logs it generates as it
// opens the device (backends/tt/op.h). The launcher points TT_METAL_PROFILER_DIR, which TT-Metalium reads as it loads,
// at out/bk_tt_runtime/runs/<pid>/tt_profiler for a run; there they are written, and only a run that ends well keeps
// them, as <out>/tt_profiler: a run that fails writes nothing to --out.
#pragma once

#include <filesystem>

namespace bk::tt {

class RunFiles {
 public:
  // The run's files for --out out_dir: what an earlier process of this process id left in their directory is removed
  // first. Nothing to do when TT_METAL_PROFILER_DIR is not set.
  explicit RunFiles(std::filesystem::path out_dir);
  ~RunFiles();  // removes them, unless kept
  RunFiles(const RunFiles&) = delete;
  RunFiles& operator=(const RunFiles&) = delete;

  // Once the device is closed after a run that ended well: the files moved to <out>/tt_profiler (an earlier run's
  // there replaced), --out made when it is missing. Throws Error when they cannot be moved.
  void keep();

 private:
  std::filesystem::path out_dir_;
  std::filesystem::path written_;  // TT_METAL_PROFILER_DIR; empty when not set
  bool kept_ = false;
};

}  // namespace bk::tt
