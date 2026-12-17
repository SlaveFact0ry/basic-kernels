// What a per-op host function returns to the runner (backends/<backend>/op.h).
#pragma once

namespace bk {

// NotImplemented ends the run like a stub: exit 2 with the sentinel line (CONTEXT §7).
enum class Status { Ok, NotImplemented };

}  // namespace bk
