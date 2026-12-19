#include "run_files.h"

#include <cstdlib>
#include <string>
#include <system_error>

#include "bk/error.h"

namespace bk::tt {

namespace fs = std::filesystem;

RunFiles::RunFiles(fs::path out_dir) : out_dir_(std::move(out_dir)) {
  if (const char* written = std::getenv("TT_METAL_PROFILER_DIR"); written != nullptr && *written != '\0') {
    written_ = written;
    std::error_code ignored;
    fs::remove_all(written_, ignored);
  }
}

RunFiles::~RunFiles() {
  if (kept_ || written_.empty()) return;
  std::error_code ignored;
  fs::remove_all(written_, ignored);
  fs::remove(written_.parent_path(), ignored);  // runs/<pid>, when empty
}

void RunFiles::keep() {
  std::error_code status;
  if (written_.empty() || !fs::exists(written_, status)) {  // nothing was written
    kept_ = true;
    return;
  }
  const fs::path kept = out_dir_ / "tt_profiler";
  fs::create_directories(out_dir_, status);
  if (!status) fs::remove_all(kept, status);
  if (!status) fs::rename(written_, kept, status);
  if (status == std::errc::cross_device_link) {  // another file system: copied, then removed
    status.clear();
    fs::copy(written_, kept, fs::copy_options::recursive, status);
    if (!status) fs::remove_all(written_, status);
  }
  if (status) {  // not kept: the destructor removes them
    throw Error("cannot move the TT runtime's files of the run from '" + written_.string() + "' to '" + kept.string() +
                "': " + status.message());
  }
  kept_ = true;
  fs::remove(written_.parent_path(), status);  // runs/<pid>, now empty
}

}  // namespace bk::tt
