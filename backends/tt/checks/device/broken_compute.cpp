// A compute kernel that does not compile, on purpose: it calls a function that is declared nowhere. For the check
// variant kernel_does_not_build (../iteration_variants.cpp), whose run must end before its first launch with one short
// line naming the compiler's error and the log of its messages. Written for basic-kernels, not derived.
#include "api/compute/compute_kernel_api.h"

void kernel_main() { this_function_is_declared_nowhere(); }
