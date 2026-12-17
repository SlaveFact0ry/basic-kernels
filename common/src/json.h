// The JSON reader of the case manifests (CONTEXT §6), private to common/src/: a small parser of the project's own,
// so that no JSON library meets the ones TT-Metalium brings into a runner. It accepts what Python's json.loads
// accepts of a UTF-8 text (as the fake runner reads the manifests: UTF-8 without a byte order mark, no key repeated
// in an object, no unpaired surrogate in a \u escape, no integer of more than 4300 digits), except that nesting
// deeper than kMaxDepth is an error (Python's limit is its recursion limit; no manifest that nests deeper than 4
// levels passes the manifest checks anyway). Like Python it takes NaN, Infinity and -Infinity, and keeps every
// integer: one beyond int64 is kept as written, so that the manifest checks can name it.
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bk::json {

inline constexpr int kMaxDepth = 64;

struct Value {
  enum class Type { Null, Bool, Integer, Real, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  std::optional<int64_t> integer;  // Integer: the value, when it fits int64
  double real = 0.0;               // Real: the value (NaN and the infinities included)
  std::string text;                // String: the value; Integer and Real: the number as written
  std::vector<Value> array;
  std::vector<Value> object;  // the members, in the order of the file, each with its key
  std::string key;            // a member's key

  const Value* find(std::string_view key) const;
};

// The reason a text is not JSON, with the byte offset where it was found.
class ParseError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

Value parse(std::string_view text);

// "object", "array", "string", "integer", "number", "true or false", "null".
std::string_view type_name(const Value& value);

// value as JSON for a message: strings, arrays and objects shortened, so that the line stays short.
std::string show(const Value& value);

}  // namespace bk::json
