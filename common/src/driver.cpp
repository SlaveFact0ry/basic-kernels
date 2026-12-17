#include "bk/driver.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "bk/cli.h"
#include "bk/error.h"
#include "bk/npy_io.h"
#include "bk/registry.h"
#include "bk/timer.h"
#include "files.h"

namespace bk {
namespace {

constexpr size_t kMessageBytes = 1000;

// message as one line of bounded length, whatever a value it names holds.
std::string one_line(std::string_view message) {
  std::string line;
  for (const char c : message.substr(0, kMessageBytes)) line += c == '\n' || c == '\r' ? ' ' : c;
  if (message.size() > kMessageBytes) {
    line += "... (" + std::to_string(message.size() - kMessageBytes) + " more bytes)";
  }
  return line;
}

void write_stdout(const std::string& text) {
  std::cout << text << std::flush;
  if (!std::cout) throw Error("cannot write to stdout");
}

void print_list(const std::vector<Variant>& variants) {
  std::string text;
  for (const Variant& variant : variants) {
    text += variant.op + " " + variant.variant + " " + std::string(kind_name(variant.kind)) + " " + variant.precision +
            " " + (variant.deterministic ? "det" : "nondet") + "\n";
  }
  write_stdout(text);
}

// Whether two paths name one directory, as Python's Path.resolve() compares them.
bool same_directory(const std::filesystem::path& a, const std::filesystem::path& b) {
  return std::filesystem::weakly_canonical(a) == std::filesystem::weakly_canonical(b);
}

int run(const RunArgs& args, const std::vector<Variant>& variants, const Runner& runner, Backend& backend) {
  const auto found = std::find_if(variants.begin(), variants.end(), [&args](const Variant& variant) {
    return variant.op == args.op && variant.variant == args.variant;
  });
  if (found == variants.end()) {
    throw Error("op " + quote(args.op) + " variant " + quote(args.variant) +
                " is not registered (see the list command)");
  }
  if (found->kind == Kind::Stub) {
    // Before the case is read or anything is written: a stub run reads and changes nothing.
    std::cerr << "BK_NOT_IMPLEMENTED op=" << found->op << " variant=" << found->variant << std::endl;
    return 2;
  }
  if (args.selftest != Selftest::None) {
    throw Error(std::string("--selftest ") + (args.selftest == Selftest::SkipOp ? "skip-op" : "drop-barrier") +
                " is not implemented in this runner yet");
  }
  if (found->kind != Kind::Passthrough && found->kind != Kind::Zeros) {
    throw Error(found->op + " " + found->variant + ": running a variant of kind " +
                std::string(kind_name(found->kind)) + " is not implemented in this runner yet");
  }
  if (same_directory(args.out_dir, args.case_dir)) {
    throw Error("--out is the case directory; the run would delete files of the case");
  }

  // The outputs of this run are deleted first (CONTEXT §7): timing.json, the mark of a complete run, before
  // anything can fail, then the outputs the manifest names, so that no file of an earlier run survives a failure.
  const std::filesystem::path timing_file = args.out_dir / "timing.json";
  remove_file_if_present(timing_file);
  const Case case_ = Case::read(args.case_dir, args.op);
  for (const ExpectedEntry& entry : case_.expected()) remove_file_if_present(args.out_dir / (entry.name + ".npy"));

  // Every file is checked before the device is opened.
  std::vector<HostTensor> inputs, expected;
  for (const InputEntry& entry : case_.inputs()) inputs.push_back(case_.load_input(entry));
  if (found->kind == Kind::Passthrough) {
    for (const ExpectedEntry& entry : case_.expected()) expected.push_back(case_.load_expected_fp32(entry));
  }
  const std::vector<HostTensor> outputs = backend.run_direct(case_, found->kind, inputs, expected);

  std::filesystem::create_directories(args.out_dir);
  for (size_t i = 0; i < outputs.size(); ++i) {
    write_npy_f32(args.out_dir / (case_.expected()[i].name + ".npy"), outputs[i]);
  }
  Timing timing;  // timer "none": a kind without an iteration loop measures no time
  timing.backend = runner.backend;
  timing.op = found->op;
  timing.variant = found->variant;
  timing.case_name = case_.name();
  timing.warmup = args.warmup;
  write_timing_json(timing_file, timing);
  return 0;
}

}  // namespace

int run_runner(int argc, char** argv, const Runner& runner, Backend& backend) {
  const std::string program = "bk_" + std::string(runner.backend);
  const CliRules rules{.program = program, .spec = runner.spec, .drop_barrier = runner.drop_barrier};
  const auto error = [&program](std::string_view message) {
    std::cerr << program << ": error: " << one_line(message) << std::endl;
  };
  try {
    // The start-up checks of the registrations come first, so that no command runs with a broken registry.
    const std::vector<Variant> variants = bk::variants(runner.ops_bit);
    const CommandLine line = parse_command_line(argc, argv, rules);
    switch (line.command) {
      case Command::Help:
        write_stdout(usage(rules, true));
        return 0;
      case Command::List:
        print_list(variants);
        return 0;
      case Command::Info: {
        std::ostringstream facts;  // printed only when all of them were read
        backend.info(facts);
        write_stdout(facts.str());
        return 0;
      }
      case Command::Run:
        return run(line.run, variants, runner, backend);
    }
    throw Error("unknown command");
  } catch (const RegistryError& registry_error) {
    for (const std::string& problem : registry_error.problems()) error(problem);
  } catch (const UsageError& usage_error) {
    std::cerr << usage(rules);
    error(usage_error.what());
  } catch (const std::bad_alloc&) {
    error("out of memory");
  } catch (const std::exception& exception) {
    error(exception.what());
  } catch (...) {
    error("an exception of unknown type");
  }
  return 1;
}

}  // namespace bk
