#include "bk/registry.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace bk {
namespace {

struct Op {
  std::string_view name;
  unsigned backends;  // kCuda, kVk and kTt or-ed
};

constexpr Op kOps[] = {
#define BK_OP(op, backends) {#op, backends},
#include "bk/ops.def"
#undef BK_OP
};

constexpr Kind kRunnerKinds[] = {Kind::Stub, Kind::Passthrough, Kind::PassthroughBf16, Kind::Zeros};

// The registrations made before main(). A function-local static, so that it exists before the first registration
// object is constructed, whatever the order in which the translation units are initialized.
std::vector<const Registration*>& registrations() {
  static std::vector<const Registration*> list;
  return list;
}

const Op* find_op(std::string_view name) {
  for (const Op& op : kOps) {
    if (op.name == name) return &op;
  }
  return nullptr;
}

bool is_reserved(std::string_view variant) {
  return std::any_of(std::begin(kRunnerKinds), std::end(kRunnerKinds),
                     [variant](Kind kind) { return kind_name(kind) == variant; });
}

// "<file name>:<line>" of a registration.
std::string where(const Registration& registration) {
  const std::string_view file = registration.file;
  const size_t slash = file.rfind('/');
  return std::string(slash == std::string_view::npos ? file : file.substr(slash + 1)) + ":" +
         std::to_string(registration.line);
}

std::string named(const Registration& registration) {
  return "registration " + std::string(registration.op) + " " + std::string(registration.variant) + " at " +
         where(registration);
}

// Every problem of ops.def and of the registrations for backend.
std::vector<std::string> problems_of(unsigned backend) {
  std::vector<std::string> problems;
  std::set<std::string_view> ops;
  for (const Op& op : kOps) {
    if (!is_name(op.name)) problems.push_back("ops.def: op " + std::string(op.name) + " is not letters, digits and _");
    if (!ops.insert(op.name).second) problems.push_back("ops.def: op " + std::string(op.name) + " is listed twice");
  }

  std::map<std::pair<std::string_view, std::string_view>, const Registration*> seen;
  for (const Registration* registration : registrations()) {
    const std::string name = named(*registration);
    const Op* op = find_op(registration->op);
    if (op == nullptr) {
      problems.push_back(name + ": op " + std::string(registration->op) + " is not in ops.def");
    } else if ((op->backends & backend) == 0) {
      problems.push_back(name + ": op " + std::string(registration->op) +
                         " is in ops.def without this runner's backend");
    }
    if (is_reserved(registration->variant)) {
      problems.push_back(name + ": variant name " + std::string(registration->variant) +
                         " is reserved for the runner's own variant of that kind; give the kernel another name");
    } else if (!is_name(registration->variant)) {
      problems.push_back(name + ": variant name is not letters, digits and _");
    }
    if (!is_name(registration->info.precision)) {
      problems.push_back(name + ": .precision is missing or not letters, digits and _ (e.g. \"fp32\")");
    }
    if (!registration->info.deterministic.has_value()) {
      problems.push_back(name + ": .deterministic is missing (true, or false when the order of additions can change)");
    }
    if (const std::string_view problem = registration->entry_problem(); !problem.empty()) {
      problems.push_back(name + ": " + std::string(problem));
    }
    const auto [first, inserted] = seen.emplace(std::pair(registration->op, registration->variant), registration);
    if (!inserted) problems.push_back(name + ": registered twice, also at " + where(*first->second));
  }
  return problems;
}

}  // namespace

Registration::Registration(std::string_view op, std::string_view variant, VariantInfo info, std::string_view file,
                           int line)
    : op(op), variant(variant), info(info), file(file), line(line) {
  registrations().push_back(this);
}

RegistryError::RegistryError(std::vector<std::string> problems)
    : std::runtime_error(problems.empty() ? "registry error" : problems.front()), problems_(std::move(problems)) {}

std::string_view kind_name(Kind kind) {
  switch (kind) {
    case Kind::Stub:
      return "stub";
    case Kind::Passthrough:
      return "passthrough";
    case Kind::PassthroughBf16:
      return "passthrough_bf16";
    case Kind::Zeros:
      return "zeros";
    case Kind::Kernel:
      return "kernel";
  }
  return "unknown";
}

std::vector<Variant> variants(unsigned backend) {
  std::vector<std::string> problems = problems_of(backend);
  if (!problems.empty()) throw RegistryError(std::move(problems));

  // The runner's own variants list fp32 and det: zeros must fail its comparison under that tolerance key, which the
  // tests look up as listed, and passthrough must equal the fp32 expected output bit for bit (CONTEXT §5, §8).
  // passthrough_bf16 (bk_tt), which puts the values through bfloat16 device tensors, lists bf16 and det; it is
  // reported, not judged under a tolerance key.
  const auto runner_variant = [](std::string_view op, Kind kind) {
    return Variant{
        std::string(op), std::string(kind_name(kind)), kind, kind == Kind::PassthroughBf16 ? "bf16" : "fp32", true,
        nullptr};
  };
  std::vector<Variant> list;
  for (const Op& op : kOps) {
    if ((op.backends & backend) == 0) continue;
    bool has_kernel = false;
    for (const Registration* registration : registrations()) {
      if (registration->op != op.name) continue;
      has_kernel = true;
      list.push_back(Variant{std::string(op.name), std::string(registration->variant), Kind::Kernel,
                             std::string(registration->info.precision), *registration->info.deterministic,
                             registration});
    }
    list.push_back(runner_variant(op.name, Kind::Passthrough));
    // bk_tt also puts the values through its bfloat16 device format (CONTEXT §5).
    if ((backend & kTt) != 0) list.push_back(runner_variant(op.name, Kind::PassthroughBf16));
    list.push_back(runner_variant(op.name, Kind::Zeros));
    // An op without a kernel is not implemented: its stub exits 2, an xfail and not a pass (CONTEXT §1.1, §1.5).
    if (!has_kernel) list.push_back(runner_variant(op.name, Kind::Stub));
  }
  // Names are letters, digits and _, all above the space that separates the fields of a `list` line, so this order
  // is also the order of the lines as strings.
  std::sort(list.begin(), list.end(),
            [](const Variant& a, const Variant& b) { return std::tie(a.op, a.variant) < std::tie(b.op, b.variant); });
  return list;
}

}  // namespace bk
