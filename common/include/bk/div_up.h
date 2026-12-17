// Integer division rounded up, for the launch sizes of the per-op host files of every backend: the number of
// blocks or workgroups of size `size` that cover `count` elements.
#pragma once

#include <concepts>

namespace bk {

// count / size rounded up, for count >= 0 and size > 0; computed without count + size - 1, which could overflow.
template <std::integral T>
constexpr T div_up(T count, T size) {
  return count / size + (count % size != 0 ? 1 : 0);
}

}  // namespace bk
