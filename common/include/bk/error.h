// The errors that end a run with exit 1, and the helpers that keep their messages on one bounded line (CONTEXT §7).
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace bk {

// An error that ends the run with exit 1; the driver prints its message as the last line of stderr.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// text in single quotes for a message on one line: bytes other than printable ASCII, the quote and the backslash
// as \xNN, and only the first 60 bytes, followed by the total length when there are more.
std::string quote(std::string_view text);

}  // namespace bk
