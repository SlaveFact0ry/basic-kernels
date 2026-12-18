// The runner command line (CONTEXT §7):
//
//   bk_<backend> run <op> --variant <v> --case <case_dir> --out <out_dir> [--warmup 10] [--iters 100]
//                [--measure] [--spec <id>=<value> ...] [--selftest skip-op|drop-barrier]
//   bk_<backend> list
//   bk_<backend> info
//   bk_tt describe [<op> --variant <v>]
//
// An option takes its value as the next argument or after "=" (--iters=5); names are never abbreviated. --measure
// takes none: measurement mode (bk/driver.h), accepted by bk_cuda and bk_vk. --spec and --selftest drop-barrier are
// accepted only by bk_vk. --selftest is for checks of the harness itself: skip-op runs
// every kind but stub through the iteration path without the op body; drop-barrier (bk_vk) records the restore
// commands without a barrier before the op's first command buffer, so that validation must report it. describe is a
// command of bk_tt only (CliRules::describe): what the registration of every variant, or of one, says about its
// device tensors, as "key: value" lines (bk/driver.h, Backend::describe); for any other runner it is an unknown
// command.
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bk/error.h"

namespace bk {

// What the command line of one runner accepts.
struct CliRules {
  std::string_view program;   // e.g. "bk_cuda": shown in the usage and in every error message
  bool spec = false;          // --spec (bk_vk)
  bool drop_barrier = false;  // --selftest drop-barrier (bk_vk)
  bool measure = false;       // --measure (bk_cuda, bk_vk)
  bool describe = false;      // the describe command (bk_tt)
};

enum class Command { Help, Run, List, Info, Describe };

enum class Selftest { None, SkipOp, DropBarrier };

// The arguments of `run`.
struct RunArgs {
  std::string op;
  std::string variant;
  std::filesystem::path case_dir;
  std::filesystem::path out_dir;
  int warmup = 10;                // at least 0
  int iters = 100;                // at least 1
  std::vector<std::string> spec;  // each <id>=<value> as given, in order (bk_vk): a decimal id, once each, and a value
  Selftest selftest = Selftest::None;
  bool measure = false;  // --measure: measurement mode (bk/driver.h)
};

// The arguments of `describe`: an op and a variant, both empty when every variant is described.
struct DescribeArgs {
  std::string op;
  std::string variant;
};

struct CommandLine {
  Command command;
  RunArgs run;            // for Command::Run
  DescribeArgs describe;  // for Command::Describe
};

// A command line that does not follow the usage. The runner prints the usage and exits 1: exit 2 is reserved for
// "not implemented" (CONTEXT §7).
class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The command line argv[1..argc-1]; throws UsageError. -h or --help in place of a command or an option asks for
// Command::Help.
CommandLine parse_command_line(int argc, const char* const argv[], const CliRules& rules);

// The usage lines; with details, also what the commands, options and exit codes mean (the help).
std::string usage(const CliRules& rules, bool details = false);

}  // namespace bk
