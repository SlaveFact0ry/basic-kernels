// A registration whose variant is not a name of letters, digits and _: compiling this file must fail with exactly
// one error, the registration macro's static_assert, which states the rule (bad_variant_name.cmake checks it).
#include "op.h"

static bk::Status launch(bk::cuda::OpCtx&) { return bk::Status::Ok; }

// clang-format off
BK_REGISTER_CUDA(op01_relu_fwd, tiled-2d, {.launch = launch}, {.precision = "fp32", .deterministic = true});
// clang-format on
