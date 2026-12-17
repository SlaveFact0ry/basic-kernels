#include "bk/error.h"

#include <array>
#include <cstdio>

namespace bk {
namespace {

constexpr size_t kQuotedBytes = 60;

}  // namespace

std::string quote(std::string_view text) {
  std::string quoted = "'";
  for (size_t i = 0; i < text.size() && i < kQuotedBytes; ++i) {
    const auto byte = static_cast<unsigned char>(text[i]);
    if (byte >= 0x20 && byte < 0x7f && byte != '\'' && byte != '\\') {
      quoted += static_cast<char>(byte);
    } else {
      std::array<char, 5> escaped{};
      std::snprintf(escaped.data(), escaped.size(), "\\x%02x", byte);
      quoted += escaped.data();
    }
  }
  quoted += "'";
  if (text.size() > kQuotedBytes) quoted += "... (" + std::to_string(text.size()) + " bytes)";
  return quoted;
}

}  // namespace bk
