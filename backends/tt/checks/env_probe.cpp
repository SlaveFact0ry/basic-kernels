// The probe that the launcher's checks load in place of the runner (backends/tt/CMakeLists.txt,
// checks/launch_environment.cmake): a library without TT-Metalium that prints what the launcher gave it, one line
// each, so that the launcher's environment is checked without a runner that could use the card. Its output:
//   pid <process id>     first: the launcher's, which loaded this library
//   arg <argument>       for each argument after the program's name, in order
//   <NAME>=<value>       for each variable below that is set, <NAME> unset for one that is not
#include <unistd.h>

#include <cstdlib>
#include <iostream>

#include "launch.h"

extern "C" int bk_tt_main(int argc, char** argv) {
  std::cout << "pid " << getpid() << "\n";
  for (int i = 1; i < argc; ++i) std::cout << "arg " << argv[i] << "\n";
  const char* names[] = {"TRACY_ONLY_LOCALHOST",   "TRACY_NO_SYS_TRACE",
                         "TT_METAL_CACHE",         "TT_METAL_INSPECTOR",
                         "TT_METAL_INSPECTOR_RPC", "TMPDIR",
                         "TT_METAL_PROFILER_DIR",  "TT_METAL_LOGS_PATH",
                         "TT_LOGGER_FILE",         "TT_METAL_SHM_TRACKING_DISABLED",
                         "OMPI_MCA_btl",           "OMPI_MCA_shmem",
                         "HWLOC_COMPONENTS",       "TT_METAL_RUNTIME_ROOT"};
  for (const char* name : names) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
      std::cout << name << " unset\n";
    } else {
      std::cout << name << "=" << value << "\n";
    }
  }
  return 0;
}
