#include "bk/cli.h"

#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdint>
#include <optional>

namespace bk {
namespace {

bool is_help(std::string_view arg) { return arg == "-h" || arg == "--help"; }

// An argument that is a value, not an option: anything not starting with "-", and a negative number, so that
// "--warmup -1" is reported as out of range rather than as a missing value. The fake runner's parser does the same.
bool is_value(std::string_view arg) {
  if (arg.empty() || arg.front() != '-') return true;
  return arg.size() > 1 && arg.find_first_not_of("0123456789", 1) == std::string_view::npos;
}

int parse_int(std::string_view option, std::string_view text, int minimum) {
  long long value = 0;
  const char* end = text.data() + text.size();
  const auto [last, error] = std::from_chars(text.data(), end, value);
  if (text.empty() || error == std::errc::invalid_argument || last != end) {
    throw UsageError(std::string(option) + ": " + quote(text) + " is not an integer");
  }
  if (error == std::errc::result_out_of_range || value > INT_MAX || value < INT_MIN) {
    throw UsageError(std::string(option) + ": " + quote(text) + " is out of range");
  }
  if (value < minimum) {
    throw UsageError(std::string(option) + " must be at least " + std::to_string(minimum) + ", got " +
                     std::to_string(value));
  }
  return static_cast<int>(value);
}

// The specialization constant id of a --spec value "<id>=<value>": the decimal id (0 to 2**32 - 1) before the "=",
// with a value after it; a UsageError for any other shape. The value's type is the shader's, checked when the
// pipeline is created (bk_vk).
uint32_t spec_id(std::string_view item) {
  const size_t equals = item.find('=');
  const std::string_view id = item.substr(0, equals);
  uint64_t value = 0;
  const auto [last, error] = std::from_chars(id.data(), id.data() + id.size(), value);
  if (equals == std::string_view::npos || equals + 1 == item.size() || id.empty() ||
      id.find_first_not_of("0123456789") != std::string_view::npos || error != std::errc() ||
      last != id.data() + id.size() || value > UINT32_MAX) {
    throw UsageError("--spec " + quote(item) +
                     ": not <id>=<value>, with the id of a specialization constant in decimal (0 to 4294967295) and "
                     "a value");
  }
  return static_cast<uint32_t>(value);
}

// "a", "a and b", "a, b and c".
std::string listing(const std::vector<std::string>& items) {
  std::string text;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) text += i + 1 == items.size() ? " and " : ", ";
    text += items[i];
  }
  return text;
}

// The options of `run`, each at most once except --spec.
struct RunOptions {
  std::optional<std::string_view> op, variant, case_dir, out_dir, warmup, iters, selftest;
  std::vector<std::string_view> spec;
  bool measure = false;
};

std::optional<std::string_view>* single_option(RunOptions& options, std::string_view name) {
  if (name == "--variant") return &options.variant;
  if (name == "--case") return &options.case_dir;
  if (name == "--out") return &options.out_dir;
  if (name == "--warmup") return &options.warmup;
  if (name == "--iters") return &options.iters;
  if (name == "--selftest") return &options.selftest;
  return nullptr;
}

// Returns nullopt for -h or --help.
std::optional<RunArgs> parse_run(const std::vector<std::string_view>& args, const CliRules& rules) {
  RunOptions options;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (is_help(arg)) return std::nullopt;
    if (is_value(arg)) {
      if (options.op) throw UsageError("run takes one op, got " + quote(*options.op) + " and " + quote(arg));
      options.op = arg;
      continue;
    }
    const size_t equals = arg.starts_with("--") ? arg.find('=') : std::string_view::npos;
    const std::string_view name = arg.substr(0, equals);
    if (name == "--measure") {  // a flag: no value
      if (equals != std::string_view::npos) throw UsageError("--measure takes no value");
      if (options.measure) throw UsageError("--measure is given more than once");
      options.measure = true;
      continue;
    }
    std::optional<std::string_view>* single = single_option(options, name);
    if (single == nullptr && name != "--spec") throw UsageError("unknown option " + quote(name));
    std::string_view value;
    if (equals != std::string_view::npos) {
      value = arg.substr(equals + 1);
    } else if (i + 1 < args.size() && is_value(args[i + 1])) {
      value = args[++i];
    } else {
      throw UsageError(std::string(name) + " needs a value");
    }
    if (single == nullptr) {
      options.spec.push_back(value);
    } else if (*single) {
      throw UsageError(std::string(name) + " is given more than once");
    } else {
      *single = value;
    }
  }

  std::vector<std::string> missing;
  if (!options.op) missing.push_back("<op>");
  if (!options.variant) missing.push_back("--variant");
  if (!options.case_dir) missing.push_back("--case");
  if (!options.out_dir) missing.push_back("--out");
  if (!missing.empty()) throw UsageError("run needs " + listing(missing));
  const auto not_empty = [](std::string_view name, std::string_view value) {
    if (value.empty()) throw UsageError(std::string(name) + " is empty");
  };
  not_empty("<op>", *options.op);
  not_empty("--variant", *options.variant);
  not_empty("--case", *options.case_dir);
  not_empty("--out", *options.out_dir);

  RunArgs run;
  run.op = *options.op;
  run.variant = *options.variant;
  run.case_dir = std::filesystem::path(*options.case_dir);
  run.out_dir = std::filesystem::path(*options.out_dir);
  if (options.warmup) run.warmup = parse_int("--warmup", *options.warmup, 0);
  if (options.iters) run.iters = parse_int("--iters", *options.iters, 1);
  if (options.measure) {
    if (!rules.measure) throw UsageError("--measure is accepted only by bk_cuda and bk_vk");
    run.measure = true;
  }
  if (!options.spec.empty()) {
    if (!rules.spec) throw UsageError("--spec is accepted only by bk_vk");
    std::vector<uint32_t> ids;
    for (const std::string_view item : options.spec) {
      const uint32_t id = spec_id(item);
      if (std::find(ids.begin(), ids.end(), id) != ids.end()) {
        throw UsageError("--spec " + std::to_string(id) + " is given more than once");
      }
      ids.push_back(id);
    }
    run.spec.assign(options.spec.begin(), options.spec.end());
  }
  if (options.selftest) {
    if (*options.selftest == "skip-op") {
      run.selftest = Selftest::SkipOp;
    } else if (*options.selftest == "drop-barrier") {
      if (!rules.drop_barrier) throw UsageError("--selftest drop-barrier is accepted only by bk_vk");
      run.selftest = Selftest::DropBarrier;
    } else {
      throw UsageError("--selftest: " + quote(*options.selftest) + " is not skip-op or drop-barrier");
    }
  }
  return run;
}

// The arguments of describe: nothing (every variant), or <op> --variant <v> in any order. Returns nullopt for -h or
// --help.
std::optional<DescribeArgs> parse_describe(const std::vector<std::string_view>& args) {
  std::optional<std::string_view> op, variant;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (is_help(arg)) return std::nullopt;
    if (is_value(arg)) {
      if (op) throw UsageError("describe takes one op, got " + quote(*op) + " and " + quote(arg));
      op = arg;
      continue;
    }
    const size_t equals = arg.starts_with("--") ? arg.find('=') : std::string_view::npos;
    const std::string_view name = arg.substr(0, equals);
    if (name != "--variant") throw UsageError("unknown option " + quote(name) + " (describe takes <op> --variant <v>)");
    if (variant) throw UsageError("--variant is given more than once");
    if (equals != std::string_view::npos) {
      variant = arg.substr(equals + 1);
    } else if (i + 1 < args.size() && is_value(args[i + 1])) {
      variant = args[++i];
    } else {
      throw UsageError("--variant needs a value");
    }
  }
  if (!op && !variant) return DescribeArgs{};
  if (!op) throw UsageError("describe --variant needs an op: describe <op> --variant <v>");
  if (!variant) throw UsageError("describe " + quote(*op) + " needs --variant <v>");
  if (op->empty()) throw UsageError("<op> is empty");
  if (variant->empty()) throw UsageError("--variant is empty");
  return DescribeArgs{std::string(*op), std::string(*variant)};
}

// The commands a runner takes, for the messages: "run, list or info", and describe where it has it.
std::string commands(const CliRules& rules) {
  return rules.describe ? "run, list, info or describe" : "run, list or info";
}

}  // namespace

CommandLine parse_command_line(int argc, const char* const argv[], const CliRules& rules) {
  std::vector<std::string_view> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  if (args.empty()) throw UsageError("a command is required: " + commands(rules));
  const std::string_view command = args.front();
  if (is_help(command)) return {Command::Help, {}, {}};
  if (command == "list" || command == "info") {
    if (args.size() == 2 && is_help(args[1])) return {Command::Help, {}, {}};
    if (args.size() > 1) throw UsageError(std::string(command) + " takes no arguments, got " + quote(args[1]));
    return {command == "list" ? Command::List : Command::Info, {}, {}};
  }
  if (command == "run") {
    const std::optional<RunArgs> run = parse_run({args.begin() + 1, args.end()}, rules);
    if (!run) return {Command::Help, {}, {}};
    return {Command::Run, *run, {}};
  }
  if (command == "describe" && rules.describe) {
    const std::optional<DescribeArgs> describe = parse_describe({args.begin() + 1, args.end()});
    if (!describe) return {Command::Help, {}, {}};
    return {Command::Describe, {}, *describe};
  }
  throw UsageError("unknown command " + quote(command) + " (" + commands(rules) + ")");
}

std::string usage(const CliRules& rules, bool details) {
  const std::string program(rules.program);
  const std::string indent(program.size() + 8, ' ');
  std::string text = "usage: " + program + " run <op> --variant <v> --case <case_dir> --out <out_dir>\n" + indent +
                     "    [--warmup N] [--iters N]" + (rules.measure ? " [--measure]" : "") +
                     (rules.spec ? " [--spec <id>=<value> ...]" : "") +
                     (rules.drop_barrier ? " [--selftest skip-op|drop-barrier]\n" : " [--selftest skip-op]\n") +
                     "       " + program + " list\n" + "       " + program + " info\n" +
                     (rules.describe ? "       " + program + " describe [<op> --variant <v>]\n" : "");
  if (!details) return text;
  text +=
      "\n"
      "commands:\n"
      "  run   run one variant of an op on one case; writes <out_dir>/<name>.npy per output, then timing.json\n"
      "  list  print the registered variants, one line each: op variant kind precision determinism, sorted\n"
      "  info  print device facts as key: value lines\n";
  if (rules.describe) {
    text +=
        "  describe\n"
        "        print what the registrations say about the device tensors, without a device: for every variant\n"
        "        in the order of list, one '<op> <variant> <key>: <value>' line per key; for one, '<key>: <value>'\n";
  }
  text +=
      "\n"
      "options of run:\n"
      "  --warmup N          untimed iterations before the timed ones (default 10, at least 0)\n"
      "  --iters N           timed iterations (default 100, at least 1)\n";
  if (rules.measure) {
    text +=
        "  --measure           measurement mode: before the first timed launch, bring the card to the state it\n"
        "                      measures in and keep it there (more launches or work of the runner's own, outside\n"
        "                      the timers); timing.json says it was on\n";
  }
  if (rules.spec) text += "  --spec ID=VALUE     a specialization constant of the shader (repeatable)\n";
  text += "  --selftest skip-op  check of the harness: the iteration path without the op body\n";
  if (rules.drop_barrier) {
    text +=
        "  --selftest drop-barrier\n"
        "                      check of the harness: restore commands without a barrier\n";
  }
  text +=
      "\n"
      "exit status: 0 success; 2 not implemented, with BK_NOT_IMPLEMENTED op=<op> variant=<v> as the last line of\n"
      "stderr; 1 any other error, with the reason as the last line of stderr\n";
  return text;
}

}  // namespace bk
