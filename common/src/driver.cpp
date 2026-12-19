#include "bk/driver.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bk/cli.h"
#include "bk/error.h"
#include "bk/npy_io.h"
#include "bk/registry.h"
#include "bk/timer.h"
#include "files.h"
#include "launch_checks.h"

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

// The describe command: every variant's description, or one variant's (Command::Describe, bk/driver.h).
void print_description(const std::vector<Variant>& variants, const DescribeArgs& args, const Backend& backend) {
  std::string text;
  if (args.op.empty()) {
    for (const Variant& variant : variants) {
      for (const auto& [key, value] : backend.describe(variant)) {
        text += variant.op + " " + variant.variant + " " + key + ": " + value + "\n";
      }
    }
  } else {
    const auto found = std::find_if(variants.begin(), variants.end(), [&args](const Variant& variant) {
      return variant.op == args.op && variant.variant == args.variant;
    });
    if (found == variants.end()) {
      throw Error("op " + quote(args.op) + " variant " + quote(args.variant) +
                  " is not registered (see the list command)");
    }
    for (const auto& [key, value] : backend.describe(*found)) text += key + ": " + value + "\n";
  }
  write_stdout(text);
}

// Whether two paths name one directory, as Python's Path.resolve() compares them.
bool same_directory(const std::filesystem::path& a, const std::filesystem::path& b) {
  return std::filesystem::weakly_canonical(a) == std::filesystem::weakly_canonical(b);
}

// The last line of stderr of a run that is not implemented (CONTEXT §7); the run exits 2.
void print_not_implemented(const Variant& variant) {
  std::cerr << "BK_NOT_IMPLEMENTED op=" << variant.op << " variant=" << variant.variant << std::endl;
}

// The median as the tests compute it (Python's statistics.median): the middle value, or the mean of the two middle
// values. values is not empty.
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

// PROVISIONAL. The longest lead-in (driver.h). Basis, driver 580.196.11: with bk_vk's work (backends/vulkan/busy.h)
// NVML reported the reference memory clock after 2.6 to 4.9 s from P3 or P8 (op00_saxpy n1x and n4x; once not within
// 6 s), its refresh of about 0.5 s included.
constexpr std::chrono::seconds kLeadInTimeout{6};

// What the lead-in did.
struct LeadIn {
  std::string outcome = "off";  // "reached", "timed out", "unavailable (<why>)", or "off" (measurement mode off)
  double ms = 0;
  int64_t warmup_launches = 0;  // the warm-up launches it added (a backend without work of its own: bk_cuda)
  bool not_implemented = false;
};

// The lead-in of measurement mode (driver.h), just before the first timed launch: until a sample counts (kNvmlRefresh
// after the reader opened) and has at least kMinMemClockRatio of the card's maximum memory clock, or kLeadInTimeout,
// either a stretch of the backend's own work (bk_vk), each finished before the next begins, or, for a backend
// without such work (bk_cuda), one more warm-up launch (warmup_launch: the same reset, op body and checks as a
// requested one, outside the timers; false when the op body is not implemented). Nothing when the state cannot be
// read. Basis for bk_cuda's, driver 580.196.11, op00_saxpy naive against the runner without a lead-in, alternating,
// 5 runs each after 20 s idle: medians unchanged (n1x 0.0143, n4x 0.0635 ms, SM clock 1695 MHz), 1606-1649 and
// 454-460 launches added in 0.94-0.97 s, every timed sample counted. A lead-in of device-to-device copies
// (cudaMemcpyAsync, about 1 s) instead moved n1x to 0.0135-0.0141 ms with the SM clock at 1860-1980 MHz.
LeadIn lead_in(Iterations& device, PowerReader& power, const std::function<bool()>& warmup_launch) {
  const auto start = std::chrono::steady_clock::now();
  LeadIn result;
  for (;;) {
    const std::optional<PowerSample> now = power.sample();
    const LeadInStep step =
        lead_in_step(now, power.max_mem_clock_mhz(), std::chrono::steady_clock::now() - start, kLeadInTimeout);
    if (step == LeadInStep::Unavailable) {
      result.outcome = "unavailable (" + power.reason() + ")";
      break;
    }
    if (step == LeadInStep::Reached) {
      result.outcome = "reached";
      break;
    }
    if (step == LeadInStep::TimedOut) {
      result.outcome = "timed out";
      break;
    }
    if (device.start_busy(true)) {
      device.finish_busy();
    } else if (warmup_launch()) {
      ++result.warmup_launches;
    } else {
      result.not_implemented = true;
      break;
    }
  }
  result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return result;
}

// The iteration path: prepare once, then --warmup untimed and --iters timed iterations, each a reset (restore and
// poison, outside the timer), the op body (inside it) and the checks after the launch (outside it, and outside the
// host wall clock: LaunchChecks). The device timer times the op body alone, and the host wall clock the same span
// from the host, device wait included (CONTEXT §7); each is the median over the timed iterations. --selftest skip-op
// leaves the body out, so nothing is timed, timing keeps timer "none", and the guards are checked once, after the
// last reset. Then the inputs are checked, once (LaunchChecks::check_inputs). Returns the outputs to write, or
// nullopt when prepare or the body is not implemented.
std::optional<RunOutputs> iterate(Backend& backend, const Case& case_, const Variant& variant,
                                  const std::vector<HostTensor>& inputs, const RunArgs& args, const Runner& runner,
                                  Timing& timing) {
  const std::unique_ptr<Iterations> device = backend.open_iterations(case_, variant, inputs, args);
  if (device->prepare() == Status::NotImplemented) return std::nullopt;
  const bool skip_op = args.selftest == Selftest::SkipOp;
  LaunchChecks checks(case_, variant);
  // The card's state before the first timed launch and after each one, and the lead-in just before the first timed
  // launch (driver.h); a skip-op run times nothing.
  std::optional<PowerReader> power;
  LeadIn lead;
  if (!skip_op && runner.power_state) power.emplace(device->device_uuid());
  std::vector<PowerSample> samples;
  const auto sample = [&] {
    if (!power) return;  // a runner that records no state (Runner::power_state)
    if (const std::optional<PowerSample> now = power->sample()) samples.push_back(*now);
  };
  // Measurement mode: the processes on the card before the first timed launch and after the last (power_state.h),
  // read outside the timed interval.
  std::optional<ProcessLists> processes;
  if (args.measure && power) processes.emplace();
  std::vector<double> wall_ms;
  const int64_t count = int64_t{args.warmup} + args.iters;
  // Every launch of the run, the warm-up launches the lead-in adds included: the number the checks give a launch.
  int64_t launches = 0;
  const auto warmup_launch = [&] {
    device->finish_busy();
    device->reset();
    if (device->body() == Status::NotImplemented) return false;
    checks.after_launch(*device, ++launches);
    return true;
  };
  for (int64_t i = 0; i < count; ++i) {
    if (args.measure && !skip_op && i == args.warmup) {
      lead = lead_in(*device, *power, warmup_launch);
      if (lead.not_implemented) return std::nullopt;
      if (processes) processes->before = power->processes();
    }
    device->finish_busy();  // nothing of the work between launches runs at the reset or in the timed interval
    device->reset();
    if (skip_op) continue;
    if (i == args.warmup) sample();  // before the first timed launch
    const auto start = std::chrono::steady_clock::now();
    const Status status = device->body();
    const auto stop = std::chrono::steady_clock::now();
    if (status == Status::NotImplemented) return std::nullopt;
    if (i >= args.warmup) {
      sample();  // after this timed launch
      if (processes && i + 1 == count) processes->after = power->processes();
      timing.iters_ms.push_back(device->device_ms());
      wall_ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    if (args.measure && i + 1 < count) device->start_busy(false);  // while the host checks this launch
    checks.after_launch(*device, ++launches);
  }
  device->finish_busy();
  if (skip_op) {
    checks.after_reset(*device);
    checks.check_inputs(*device, inputs, "after the last reset (--selftest skip-op runs no launch)");
  } else {
    checks.check_inputs(*device, inputs, "after launch " + std::to_string(launches) + ", the last");
    timing.timer = runner.device_timer;
    timing.median_ms = median(timing.iters_ms);
    timing.host_wall_ms = median(wall_ms);
    if (power) {  // "measure" and power_state with comparable, for a runner that records the card's state
      timing.power = power_record(samples, static_cast<size_t>(args.iters) + 1, power->max_mem_clock_mhz(),
                                  power->max_core_clock_mhz(), power->reason(), processes);
      timing.measure = args.measure;
      timing.power->lead_in = lead.outcome;
      timing.power->lead_in_ms = lead.ms;
      timing.power->busy_stretches = device->busy_stretches();
      timing.power->extra_warmup_launches = lead.warmup_launches;
    }
  }
  device->close();
  if (runner.spec) timing.spec = device->specialization();
  return checks.take();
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
    print_not_implemented(*found);
    return 2;
  }
  // A kernel runs on the iteration path; passthrough, passthrough_bf16 and zeros, which have no op body, run
  // directly, except under --selftest skip-op, which takes every kind through the iteration path without its body.
  const bool iterated = found->kind == Kind::Kernel || args.selftest == Selftest::SkipOp;
  // --selftest drop-barrier and --spec (bk_vk only) concern the op body's command buffers and pipelines: a kernel's.
  if (args.selftest == Selftest::DropBarrier && found->kind != Kind::Kernel) {
    throw Error(
        "--selftest drop-barrier records the restore into the op body's first command buffer, and a variant "
        "of kind " +
        std::string(kind_name(found->kind)) + " has no op body");
  }
  if (!args.spec.empty() && !iterated) {
    throw Error("--spec sets specialization constants of the pipelines of a kernel's shaders, and a run of kind " +
                std::string(kind_name(found->kind)) + " creates no pipeline");
  }
  if (same_directory(args.out_dir, args.case_dir)) {
    throw Error("--out is the case directory; the run would delete files of the case");
  }

  // The outputs of this run are deleted first (CONTEXT §7): timing.json, the mark of a complete run, before
  // anything can fail, then the outputs the manifest names and their envelope files (written by a nondeterministic
  // kernel's run only, deleted by every run), so that no file of an earlier run survives a failure.
  const std::filesystem::path timing_file = args.out_dir / "timing.json";
  remove_file_if_present(timing_file);
  const Case case_ = Case::read(args.case_dir, args.op);
  for (const ExpectedEntry& entry : case_.expected()) {
    for (const char* suffix : {".npy", ".min.npy", ".max.npy"}) {
      remove_file_if_present(args.out_dir / (entry.name + suffix));
    }
  }

  // Every file is checked before the device is opened. Only a direct passthrough or passthrough_bf16 run reads
  // expected values: under --selftest skip-op the body that would write them is left out.
  std::vector<HostTensor> inputs, expected;
  for (const InputEntry& entry : case_.inputs()) inputs.push_back(case_.load_input(entry));
  if ((found->kind == Kind::Passthrough || found->kind == Kind::PassthroughBf16) && !iterated) {
    for (const ExpectedEntry& entry : case_.expected()) expected.push_back(case_.load_expected_fp32(entry));
  }
  Timing timing;  // timer "none" unless the iteration path times the op body
  timing.backend = runner.backend;
  timing.op = found->op;
  timing.variant = found->variant;
  timing.case_name = case_.name();
  timing.warmup = args.warmup;
  if (runner.spec) timing.spec.emplace();  // bk_vk: {} unless the run created pipelines (iterate)
  RunOutputs outputs;
  if (iterated) {
    std::optional<RunOutputs> written = iterate(backend, case_, *found, inputs, args, runner, timing);
    if (!written) {  // nothing is written: the device is closed and the outputs of this run were deleted above
      print_not_implemented(*found);
      return 2;
    }
    outputs = std::move(*written);
  } else {
    outputs.last = backend.run_direct(case_, found->kind, inputs, expected, args);
  }

  std::filesystem::create_directories(args.out_dir);
  for (size_t i = 0; i < outputs.last.size(); ++i) {
    write_npy_f32(args.out_dir / (case_.expected()[i].name + ".npy"), outputs.last[i]);
  }
  for (size_t i = 0; i < outputs.min.size(); ++i) {
    write_npy_f32(args.out_dir / (case_.expected()[i].name + ".min.npy"), outputs.min[i]);
    write_npy_f32(args.out_dir / (case_.expected()[i].name + ".max.npy"), outputs.max[i]);
  }
  write_timing_json(timing_file, timing);
  return 0;
}

}  // namespace

Description Backend::describe(const Variant&) const { throw Error("this runner has no describe command"); }

int run_runner(int argc, char** argv, const Runner& runner, Backend& backend) {
  const std::string program = "bk_" + std::string(runner.backend);
  const CliRules rules{.program = program,
                       .spec = runner.spec,
                       .drop_barrier = runner.drop_barrier,
                       .measure = runner.measure,
                       .describe = runner.describe};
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
      case Command::Describe:
        print_description(variants, line.describe, backend);
        return 0;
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
