// A case directory: its manifest.json, checked as the contract asks (CONTEXT §6), and its .npy files.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "bk/tensor.h"

namespace bk {

struct InputEntry {
  std::string name;
  std::string file;  // a file name in the case directory
  Dtype dtype;
  Shape shape;
};

struct ExpectedEntry {
  std::string name;
  std::string fp64;  // file names in the case directory
  std::string fp32;
  Shape shape;
};

class Case {
 public:
  // Reads <dir>/manifest.json for a run of op and checks it; throws Error naming the file and the rule broken.
  // The manifest has exactly the keys op, case, seed, ref_commit, layout, inputs, expected, params; op is the op
  // run, layout NCHW; every tensor name is letters, digits and _, every file a bare file name, every input float32
  // or int32, every shape a list of rank 1 to 32 with at most 2**30 elements; expected is not empty; an in-place
  // tensor (a name in inputs and in expected) is float32 of one shape in both; every param a finite number.
  static Case read(const std::filesystem::path& dir, std::string_view op);

  const std::filesystem::path& dir() const { return dir_; }
  const std::string& name() const { return name_; }  // the manifest's "case"
  const std::vector<InputEntry>& inputs() const { return inputs_; }
  const std::vector<ExpectedEntry>& expected() const { return expected_; }  // in the manifest's order

  // Whether name is in inputs and in expected: the kernel reads the tensor and overwrites it in the same buffer.
  bool in_place(std::string_view name) const;

  // A param as float32 (an integer or a real number within float32's range) or as int64 (an integer); a param
  // that is missing or of another type is an Error.
  float param_f32(std::string_view name) const;
  int64_t param_i64(std::string_view name) const;

  // An input's values, and an output's fp32 expected values, read after their .npy headers are checked against
  // the entry (npy_io.h). Only passthrough reads expected values; the other kinds take the shapes alone.
  HostTensor load_input(const InputEntry& entry) const;
  HostTensor load_expected_fp32(const ExpectedEntry& entry) const;

 private:
  struct Param {
    std::string name;
    bool integer;      // a JSON integer, else a real number
    std::string text;  // as written
    double value;      // as double (an integer beyond 2**53 rounded)
  };

  const Param& param(std::string_view name) const;
  std::string where() const;  // <dir>/manifest.json, for messages

  std::filesystem::path dir_;
  std::string name_;
  std::vector<InputEntry> inputs_;
  std::vector<ExpectedEntry> expected_;
  std::vector<Param> params_;
};

}  // namespace bk
