#include "json.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <unordered_set>
#include <utility>

#include "bk/error.h"

namespace bk::json {
namespace {

// Python's json refuses an integer of more digits (sys.int_info.default_max_str_digits), so the fake runner does.
constexpr size_t kMaxIntegerDigits = 4300;
constexpr size_t kShownNumberBytes = 40;
constexpr size_t kShownItems = 6;
constexpr int kShownDepth = 3;

bool is_digit(char c) { return c >= '0' && c <= '9'; }

class Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  Value document() {
    check_utf8();
    skip_space();
    Value value = parse_value(1);
    skip_space();
    if (pos_ != text_.size()) fail("extra data after the value");
    return value;
  }

 private:
  [[noreturn]] void fail(const std::string& reason) const {
    throw ParseError(reason + " at byte " + std::to_string(pos_));
  }

  // Python reads the bytes as UTF-8 first: any invalid sequence makes the file not JSON.
  void check_utf8() {
    const auto* bytes = reinterpret_cast<const unsigned char*>(text_.data());
    for (size_t i = 0; i < text_.size();) {
      const unsigned char lead = bytes[i];
      size_t length = 1;
      unsigned char low = 0x80, high = 0xbf;  // the range of the second byte
      if (lead < 0x80) {
        ++i;
        continue;
      } else if (lead >= 0xc2 && lead <= 0xdf) {
        length = 2;
      } else if (lead >= 0xe0 && lead <= 0xef) {
        length = 3;
        if (lead == 0xe0) low = 0xa0;   // no overlong forms
        if (lead == 0xed) high = 0x9f;  // no surrogates
      } else if (lead >= 0xf0 && lead <= 0xf4) {
        length = 4;
        if (lead == 0xf0) low = 0x90;
        if (lead == 0xf4) high = 0x8f;  // up to U+10FFFF
      } else {
        pos_ = i;
        fail("invalid UTF-8");
      }
      for (size_t k = 1; k < length; ++k) {
        const unsigned char next = i + k < text_.size() ? bytes[i + k] : 0;
        if (next < (k == 1 ? low : 0x80) || next > (k == 1 ? high : 0xbf)) {
          pos_ = i;
          fail("invalid UTF-8");
        }
      }
      i += length;
    }
  }

  void skip_space() {
    while (pos_ < text_.size() &&
           (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' || text_[pos_] == '\r')) {
      ++pos_;
    }
  }

  static Value real(std::string text, double number) {
    Value value;
    value.type = Value::Type::Real;
    value.text = std::move(text);
    value.real = number;
    return value;
  }

  bool consume(std::string_view word) {
    if (text_.substr(pos_, word.size()) != word) return false;
    pos_ += word.size();
    return true;
  }

  Value parse_value(int depth) {
    if (pos_ >= text_.size()) fail("unexpected end of the text");
    Value value;
    const char c = text_[pos_];
    if (c == '{' || c == '[') {
      if (depth > kMaxDepth) fail("nested more than " + std::to_string(kMaxDepth) + " levels deep");
      return c == '{' ? parse_object(depth) : parse_array(depth);
    }
    if (c == '"') {
      value.type = Value::Type::String;
      value.text = parse_string();
    } else if (consume("true")) {
      value.type = Value::Type::Bool;
      value.boolean = true;
    } else if (consume("false")) {
      value.type = Value::Type::Bool;
    } else if (consume("null")) {
      value.type = Value::Type::Null;
    } else if (consume("NaN")) {
      value = real("NaN", std::numeric_limits<double>::quiet_NaN());
    } else if (consume("Infinity")) {
      value = real("Infinity", std::numeric_limits<double>::infinity());
    } else if (consume("-Infinity")) {
      value = real("-Infinity", -std::numeric_limits<double>::infinity());
    } else if (c == '-' || is_digit(c)) {
      value = parse_number();
    } else {
      fail("unexpected character");
    }
    return value;
  }

  Value parse_object(int depth) {
    Value value;
    value.type = Value::Type::Object;
    std::unordered_set<std::string> keys;
    ++pos_;  // {
    skip_space();
    if (consume("}")) return value;
    while (true) {
      if (pos_ >= text_.size() || text_[pos_] != '"') fail("expected a key in double quotes");
      std::string key = parse_string();
      if (!keys.insert(key).second) fail("key " + quote(key) + " repeated in an object");
      skip_space();
      if (!consume(":")) fail("expected ':'");
      skip_space();
      value.object.push_back(parse_value(depth + 1));
      value.object.back().key = std::move(key);
      skip_space();
      if (consume("}")) return value;
      if (!consume(",")) fail("expected ',' or '}'");
      skip_space();
    }
  }

  Value parse_array(int depth) {
    Value value;
    value.type = Value::Type::Array;
    ++pos_;  // [
    skip_space();
    if (consume("]")) return value;
    while (true) {
      value.array.push_back(parse_value(depth + 1));
      skip_space();
      if (consume("]")) return value;
      if (!consume(",")) fail("expected ',' or ']'");
      skip_space();
    }
  }

  unsigned hex4() {
    unsigned code = 0;
    for (int k = 0; k < 4; ++k) {
      if (pos_ >= text_.size()) fail("unexpected end of the text");
      const char c = text_[pos_++];
      code <<= 4;
      if (is_digit(c)) {
        code |= static_cast<unsigned>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        code |= static_cast<unsigned>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        code |= static_cast<unsigned>(c - 'A' + 10);
      } else {
        fail("invalid \\u escape");
      }
    }
    return code;
  }

  static void append_utf8(std::string& out, unsigned code) {
    if (code < 0x80) {
      out += static_cast<char>(code);
    } else if (code < 0x800) {
      out += static_cast<char>(0xc0 | (code >> 6));
      out += static_cast<char>(0x80 | (code & 0x3f));
    } else if (code < 0x10000) {
      out += static_cast<char>(0xe0 | (code >> 12));
      out += static_cast<char>(0x80 | ((code >> 6) & 0x3f));
      out += static_cast<char>(0x80 | (code & 0x3f));
    } else {
      out += static_cast<char>(0xf0 | (code >> 18));
      out += static_cast<char>(0x80 | ((code >> 12) & 0x3f));
      out += static_cast<char>(0x80 | ((code >> 6) & 0x3f));
      out += static_cast<char>(0x80 | (code & 0x3f));
    }
  }

  std::string parse_string() {
    ++pos_;  // "
    std::string out;
    while (true) {
      if (pos_ >= text_.size()) fail("unterminated string");
      const char c = text_[pos_++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in a string");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (pos_ >= text_.size()) fail("unterminated string");
      const char escape = text_[pos_++];
      switch (escape) {
        case '"':
        case '\\':
        case '/':
          out += escape;
          break;
        case 'b':
          out += '\b';
          break;
        case 'f':
          out += '\f';
          break;
        case 'n':
          out += '\n';
          break;
        case 'r':
          out += '\r';
          break;
        case 't':
          out += '\t';
          break;
        case 'u': {
          unsigned code = hex4();
          if (code >= 0xdc00 && code <= 0xdfff) fail("unpaired surrogate in a \\u escape");
          if (code >= 0xd800 && code <= 0xdbff) {
            if (!consume("\\u")) fail("unpaired surrogate in a \\u escape");
            const unsigned low = hex4();
            if (low < 0xdc00 || low > 0xdfff) fail("unpaired surrogate in a \\u escape");
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
          }
          append_utf8(out, code);
          break;
        }
        default:
          fail("invalid escape in a string");
      }
    }
  }

  Value parse_number() {
    const size_t start = pos_;
    bool integer = true;
    consume("-");
    if (pos_ < text_.size() && text_[pos_] == '0') {
      ++pos_;
    } else if (pos_ < text_.size() && is_digit(text_[pos_])) {
      while (pos_ < text_.size() && is_digit(text_[pos_])) ++pos_;
    } else {
      fail("invalid number");
    }
    if (pos_ < text_.size() && text_[pos_] == '.') {
      integer = false;
      ++pos_;
      if (pos_ >= text_.size() || !is_digit(text_[pos_])) fail("invalid number");
      while (pos_ < text_.size() && is_digit(text_[pos_])) ++pos_;
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      integer = false;
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      if (pos_ >= text_.size() || !is_digit(text_[pos_])) fail("invalid number");
      while (pos_ < text_.size() && is_digit(text_[pos_])) ++pos_;
    }
    Value value;
    value.text = std::string(text_.substr(start, pos_ - start));
    const size_t digits = value.text.size() - (value.text.front() == '-' ? 1 : 0);
    if (integer && digits > kMaxIntegerDigits) {
      pos_ = start;
      fail("an integer of " + std::to_string(digits) + " digits, more than " + std::to_string(kMaxIntegerDigits));
    }
    if (integer) {
      value.type = Value::Type::Integer;
      int64_t parsed = 0;
      const char* end = value.text.data() + value.text.size();
      const auto [last, error] = std::from_chars(value.text.data(), end, parsed);
      if (error == std::errc() && last == end) value.integer = parsed;
    } else {
      // strtod rounds as Python's float() does: overflow gives an infinity, underflow 0 or a subnormal. The
      // runner never calls setlocale, so the decimal point is '.'.
      value.type = Value::Type::Real;
      value.real = std::strtod(value.text.c_str(), nullptr);
    }
    return value;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

void show_into(std::string& out, const Value& value, int depth) {
  switch (value.type) {
    case Value::Type::Null:
      out += "null";
      return;
    case Value::Type::Bool:
      out += value.boolean ? "true" : "false";
      return;
    case Value::Type::Integer:
    case Value::Type::Real:
      out += value.text.substr(0, kShownNumberBytes);
      if (value.text.size() > kShownNumberBytes) out += "... (" + std::to_string(value.text.size()) + " characters)";
      return;
    case Value::Type::String:
      out += quote(value.text);
      return;
    case Value::Type::Array:
    case Value::Type::Object: {
      const bool array = value.type == Value::Type::Array;
      const size_t count = array ? value.array.size() : value.object.size();
      out += array ? "[" : "{";
      if (depth >= kShownDepth && count > 0) {
        out += "...";
      } else {
        for (size_t i = 0; i < count && i < kShownItems; ++i) {
          if (i > 0) out += ", ";
          if (!array) out += quote(value.object[i].key) + ": ";
          show_into(out, array ? value.array[i] : value.object[i], depth + 1);
        }
        if (count > kShownItems) out += ", ... (" + std::to_string(count) + " items)";
      }
      out += array ? "]" : "}";
      return;
    }
  }
}

}  // namespace

const Value* Value::find(std::string_view key) const {
  for (const Value& member : object) {
    if (member.key == key) return &member;
  }
  return nullptr;
}

Value parse(std::string_view text) { return Parser(text).document(); }

std::string_view type_name(const Value& value) {
  switch (value.type) {
    case Value::Type::Null:
      return "null";
    case Value::Type::Bool:
      return "true or false";
    case Value::Type::Integer:
      return "integer";
    case Value::Type::Real:
      return "number";
    case Value::Type::String:
      return "string";
    case Value::Type::Array:
      return "array";
    case Value::Type::Object:
      return "object";
  }
  return "value";
}

std::string show(const Value& value) {
  std::string out;
  show_into(out, value, 0);
  return out;
}

}  // namespace bk::json
