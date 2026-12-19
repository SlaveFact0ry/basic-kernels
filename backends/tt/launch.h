// What the launcher bk_tt (launcher.cpp) and the libraries it loads share.
#pragma once

// The entry of a library that the launcher loads (dlopen) once it has set the TT runtime's environment: the runner
// (runner.cpp) and the checks' copies of it. It takes the command line as main() would and returns the exit code.
extern "C" int bk_tt_main(int argc, char** argv);

namespace bk::tt {

inline constexpr const char* kEntry = "bk_tt_main";

}  // namespace bk::tt
