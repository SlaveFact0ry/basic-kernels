// The kernel directory of the library this file is compiled into (iterations.h, kKernelDir): BK_TT_KERNEL_DIR, which
// backends/tt/CMakeLists.txt sets for each library (the runner's backends/tt/kernels/, a check runner's own).
#include "iterations.h"

#ifndef BK_TT_KERNEL_DIR
#error "kernel_dir.cpp is compiled with BK_TT_KERNEL_DIR defined"
#endif

namespace bk::tt {

extern const char* const kKernelDir = BK_TT_KERNEL_DIR;

}  // namespace bk::tt
