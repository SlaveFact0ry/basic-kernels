// bk_tt, the launcher of the Tenstorrent runner. It links no TT library: it checks the environment, sets the TT
// runtime's (op.h lists every variable), and executes the real runner, which links TT-Metalium. The environment has
// to be in place before the real runner starts, since the TT library reads part of it while it loads, before main():
// its profiler client (Tracy) starts listening then, reading TRACY_ONLY_LOCALHOST, and starts sampling the process
// unless TRACY_NO_SYS_TRACE is 1; the profiler's log paths are fixed then from TT_METAL_PROFILER_DIR.
//
// It refuses to start (exit 1, "bk_tt: error: <reason>" as the last line of stderr) when a variable that changes the
// card's settings beyond the process is set, when TT_METAL_RUNTIME_ROOT names another directory than the checkout the
// build was configured with, and when that checkout has no runtime/sfpi. It creates the temporary directory and
// nothing else: --out and its tt_profiler are the real runner's to create, and a run that ends before its outputs
// (a stub, a usage error) creates neither.
//
// Built once per real runner (backends/tt/CMakeLists.txt), with these definitions:
//   BK_TT_RUNNER        the real runner it executes
//   BK_TT_ROOT_DEFAULT  the TT-Metalium checkout ($TT_METAL_HOME at configure time)
//   BK_TT_CACHE_DIR     TT_METAL_CACHE
//   BK_TT_RUNTIME_DIR   the directory of the temporary files and of the profiler files of every command but run
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "launch.h"

#if !defined(BK_TT_RUNNER) || !defined(BK_TT_ROOT_DEFAULT) || !defined(BK_TT_CACHE_DIR) || !defined(BK_TT_RUNTIME_DIR)
#error "the launcher is built with BK_TT_RUNNER, BK_TT_ROOT_DEFAULT, BK_TT_CACHE_DIR and BK_TT_RUNTIME_DIR defined"
#endif

namespace {

namespace fs = std::filesystem;

// The variables with which the TT runtime changes the card's settings beyond this process. TT_METAL_TDP_LIMIT_WATTS
// hands the card's firmware a power limit when the device is opened, and the limit stays until the chip is reset
// (tt_metal/llrt/rtoptions.cpp and tt_metal/llrt/tt_cluster.cpp at the pinned commit). It is the only variable of
// the runtime's options of that kind; the others last as long as the process.
constexpr const char* kCardSettings[] = {"TT_METAL_TDP_LIMIT_WATTS"};

constexpr const char* kRootVariable = "TT_METAL_RUNTIME_ROOT";

void error(std::string_view message) { std::cerr << "bk_tt: error: " << message << std::endl; }

// Whether two paths name one existing directory (symbolic links resolved).
bool same_directory(const fs::path& a, const fs::path& b) {
  std::error_code ignored;
  const fs::path first = fs::canonical(a, ignored);
  if (first.empty()) return false;
  const fs::path second = fs::canonical(b, ignored);
  return first == second && fs::is_directory(first, ignored);
}

// The --out of a run's command line, as written ("--out X" or "--out=X"); empty for another command or none. A command
// line that the real runner refuses as a usage error gets whatever this finds, and the run writes nothing.
std::string run_out(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "run") return {};
  for (int i = 2; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--out") return i + 1 < argc ? argv[i + 1] : "";
    if (arg.starts_with("--out=")) return std::string(arg.substr(6));
  }
  return {};
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> problems;
  for (const char* name : kCardSettings) {
    if (std::getenv(name) != nullptr) {
      problems.push_back(std::string(name) +
                         " is set: with it the TT runtime changes a setting of the card that stays after this process "
                         "ends (the power limit, until the chip is reset); unset it");
    }
  }
  const fs::path root = BK_TT_ROOT_DEFAULT;
  if (const char* given = std::getenv(kRootVariable); given != nullptr && !same_directory(given, root)) {
    problems.push_back(std::string(kRootVariable) + " is '" + given +
                       "', not the TT-Metalium checkout this build was configured with ('" + root.string() +
                       "'); unset it or set it to that directory");
  }
  std::error_code status;
  if (!fs::is_directory(root / "runtime" / "sfpi", status)) {
    problems.push_back("the TT-Metalium checkout '" + root.string() +
                       "' has no runtime/sfpi, the kernel compiler it requires (without it the runtime would use "
                       "another one without a word)");
  }
  if (!problems.empty()) {
    for (const std::string& problem : problems) error(problem);
    return 1;
  }

  const fs::path runtime = BK_TT_RUNTIME_DIR;
  const fs::path temporary = runtime / "tmp";
  fs::create_directories(temporary, status);
  if (status) {
    error("cannot create the temporary directory '" + temporary.string() + "': " + status.message());
    return 1;
  }
  fs::path profiler = runtime / "profiler";
  if (const std::string out = run_out(argc, argv); !out.empty()) {
    profiler = fs::absolute(out, status) / "tt_profiler";
    if (status) {
      error("--out '" + out + "': " + status.message());
      return 1;
    }
  }
  const std::pair<const char*, std::string> environment[] = {
      {"TRACY_ONLY_LOCALHOST", "1"},
      {"TRACY_NO_SYS_TRACE", "1"},
      {"TT_METAL_CACHE", BK_TT_CACHE_DIR},
      {"TT_METAL_INSPECTOR", "0"},
      {"TT_METAL_INSPECTOR_RPC", "0"},
      {"TMPDIR", temporary.string()},
      {"TT_METAL_PROFILER_DIR", profiler.string()},
      {"TT_METAL_LOGS_PATH", (profiler / "logs").string()},
      // The TT library's log (tt-logger), which goes to stdout otherwise, before and after the command's own output.
      {"TT_LOGGER_FILE", (profiler / "logs" / "tt_metal.log").string()},
      // No segment in the system's shared memory for tt-smi's view of the card's memory.
      {"TT_METAL_SHM_TRACKING_DISABLED", "1"},
      // MPI, which the TT library initialises when it opens the device (one process here): no TCP listener on every
      // interface and no segment in the system's shared memory (btl self only), no probe of the shared memory
      // (shmem mmap: the session directory, under TMPDIR); and no GPU driver loaded to list the machine's devices
      // (hwloc's OpenCL and OpenGL components, which OpenMPI's topology would use).
      {"OMPI_MCA_btl", "self"},
      {"OMPI_MCA_shmem", "mmap"},
      {"HWLOC_COMPONENTS", "-gl,-opencl"},
      {bk::tt::kLaunchedVariable, "1"},
  };
  for (const auto& [name, value] : environment) {
    if (setenv(name, value.c_str(), 1) != 0) {
      error(std::string("cannot set ") + name + ": " + std::strerror(errno));
      return 1;
    }
  }
  if (std::getenv(kRootVariable) == nullptr && setenv(kRootVariable, root.c_str(), 1) != 0) {
    error(std::string("cannot set ") + kRootVariable + ": " + std::strerror(errno));
    return 1;
  }

  execv(BK_TT_RUNNER, argv);
  error(std::string("cannot start the runner '") + BK_TT_RUNNER + "': " + std::strerror(errno));
  return 1;
}
