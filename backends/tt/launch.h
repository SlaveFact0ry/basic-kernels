// What the launcher bk_tt (launcher.cpp) and the real runner it executes (runner.cpp) share.
#pragma once

namespace bk::tt {

// Set to "1" by the launcher, after it has set the TT runtime's environment (op.h); the real runner refuses to start
// without it, so that the TT library never runs a command in an environment that the launcher did not set.
inline constexpr const char* kLaunchedVariable = "BK_TT_LAUNCHED";

}  // namespace bk::tt
