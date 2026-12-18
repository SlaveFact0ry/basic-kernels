// The (op, variant) registry of a runner (CONTEXT §5, §7): the kernel variants that per-op host files register, and
// the variants every runner provides for each op of ops.def.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bk {

// A backend's bit in the backend sets of ops.def.
inline constexpr unsigned kCuda = 1u << 0;
inline constexpr unsigned kVk = 1u << 1;
inline constexpr unsigned kTt = 1u << 2;

// Whether text is a name of a `list` line (an op, a variant, a precision): letters, digits and _, at least one.
constexpr bool is_name(std::string_view text) {
  for (const char c : text) {
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return false;
  }
  return !text.empty();
}

// The kinds `list` prints. Every kind but Kernel is provided by the runner under the variant name of the same name
// (kind_name), so those names are reserved: a kernel cannot be registered under one.
enum class Kind { Stub, Passthrough, PassthroughBf16, Zeros, Kernel };

std::string_view kind_name(Kind kind);

// The tolerance key of a kernel variant (CONTEXT §8), given at its registration. Both fields are required.
struct VariantInfo {
  std::string_view precision;         // e.g. "fp32" or "bf16": letters, digits and _
  std::optional<bool> deterministic;  // false when the order of additions can change between runs (atomics)
};

// A kernel registration: the static object that a BK_REGISTER_<BACKEND> macro defines in a per-op host file. Its
// constructor records it before main() runs; variants() checks the records when the runner starts. A backend's
// registration type derives from this one and adds the backend's entry.
struct Registration {
  Registration(std::string_view op, std::string_view variant, VariantInfo info, std::string_view file, int line);
  Registration(const Registration&) = delete;
  Registration& operator=(const Registration&) = delete;
  virtual ~Registration() = default;

  // What the backend's entry lacks for the runner to run the variant, e.g. ".launch is missing"; empty when it is
  // complete. Checked when the runner starts, with the fields below, so that a missing host function is a start-up
  // error and never a call through a null pointer.
  virtual std::string_view entry_problem() const { return {}; }

  std::string_view op;
  std::string_view variant;
  VariantInfo info;
  std::string_view file;  // where the macro is, for the start-up error messages
  int line;
};

// One line of `list`: op variant kind precision determinism.
struct Variant {
  std::string op;
  std::string variant;
  Kind kind;
  std::string precision;
  bool deterministic;
  const Registration* registration;  // the kernel's registration; nullptr for the other kinds
};

// The registrations are wrong; one message per problem. The runner exits 1 at start-up.
class RegistryError : public std::runtime_error {
 public:
  explicit RegistryError(std::vector<std::string> problems);
  const std::vector<std::string>& problems() const { return problems_; }

 private:
  std::vector<std::string> problems_;
};

// The variants of the runner of one backend (kCuda, kVk or kTt), sorted by op and variant: for each op of ops.def
// that runs on the backend, its registered kernels, passthrough, passthrough_bf16 (kTt only), zeros, and stub when it
// has no kernel. Throws
// RegistryError, naming every problem, when a registration names an op that is not one of the backend's ops in
// ops.def, uses a reserved variant name, repeats an (op, variant) pair, lacks a valid precision or determinism, or
// has an incomplete entry (Registration::entry_problem).
std::vector<Variant> variants(unsigned backend);

}  // namespace bk

// Defines the static registration object of one kernel variant; the BK_REGISTER_<BACKEND> macros expand to this
// with their backend's registration type.
//
// op and variant are written as bare names of letters, digits and _ (they name the per-op files, CONTEXT §3, and
// the fields of a `list` line); anything else stops the compilation at the static_assert with that rule as its
// message. The variant is only turned into a string, never into part of an identifier, so a name such as tiled-2d
// meets that one message and no syntax error. The object is named bk_registration_<op>_<line>: the prefix finds the
// registrations in a binary (nm), and the line keeps two registrations in one file apart, so that a duplicate there
// compiles and is reported at start-up like any other.
#define BK_DETAIL_CONCAT_(a, b) a##b
#define BK_DETAIL_CONCAT(a, b) BK_DETAIL_CONCAT_(a, b)
#define BK_DEFINE_REGISTRATION(type, op, variant, ...)                                                                \
  static_assert(                                                                                                      \
      ::bk::is_name(#op) && ::bk::is_name(#variant),                                                                  \
      "the op and the variant of a registration are names of letters, digits and _ (CONTEXT.md section 3), not: " #op \
      " " #variant);                                                                                                  \
  static const type BK_DETAIL_CONCAT(bk_registration_##op##_, __LINE__) {                                             \
    #op, #variant, __VA_ARGS__, __FILE__, __LINE__                                                                    \
  }
