// op00_saxpy, variant naive: the host side of shaders/op00_saxpy_naive.comp, the harness's check op (CONTEXT §5) and
// the example that per-op host files follow; "host setting" marks what each op decides for itself.
#include "op.h"

static bk::Status run(bk::vk::OpCtx& c) {
  const auto& x = c.in("x");
  auto& y = c.out("y");  // in place
  const auto& pipe = c.pipeline("op00_saxpy_naive",
                                {.bindings = 2, .push_bytes = 8, .spec = {{0, 256u}}});  // host setting: workgroup size
  const auto& set = c.descriptor_set("xy", pipe, {x, y});
  const struct {
    uint32_t n;  // the element count: a shader's length() includes the guard after the tensor (op.h)
    float a;
  } push{static_cast<uint32_t>(x.numel()), c.param_f32("a")};
  auto& cmd = c.begin();  // host setting: one command buffer, one submission
  cmd.bind(pipe, set);
  cmd.push(pipe, push);
  cmd.dispatch(bk::div_up(push.n, pipe.spec_u32(0)), 1, 1);  // spec_u32 gives the value --spec set, if any
  c.wait(c.submit(cmd));
  return bk::Status::Ok;
}
BK_REGISTER_VK(op00_saxpy, naive, run, {.precision = "fp32", .deterministic = true});
