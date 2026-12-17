#include "bk/case.h"

#include <algorithm>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <cstdlib>

#include "bk/error.h"
#include "bk/npy_io.h"
#include "bk/registry.h"
#include "files.h"
#include "json.h"

namespace bk {
namespace {

using json::Value;

constexpr std::string_view kManifestFile = "manifest.json";
constexpr std::string_view kManifestKeys[] = {"op",     "case",   "seed",     "ref_commit",
                                              "layout", "inputs", "expected", "params"};  // CONTEXT §6
constexpr std::string_view kInputKeys[] = {"dtype", "file", "shape"};                     // sorted
constexpr std::string_view kExpectedKeys[] = {"fp32", "fp64", "shape"};                   // sorted
constexpr std::string_view kLayout = "NCHW";

// Limits of the runner, not of the contract, the fake runner's as well, so that a wrong manifest cannot make the
// runner read, allocate or write without bound:
// - every shape: at most 32 dimensions and at most 2**30 elements in a dimension and in the tensor;
// - the case: at most 2**30 elements in all its tensors together (inputs and expected outputs), 4 GiB as float32.
//   A performance case such as ref/case_spec.py's example (512, 64, 56, 56), about 1.03e8 elements, fits about ten
//   times; a run then holds at most 4 GiB in device buffers (of the 24 GB card), at most about 8 GiB in host memory
//   (the inputs, the expected outputs passthrough uploads, the outputs downloaded), and writes at most 4 GiB;
// - the manifest file: at most 1 MiB, read before it is parsed (the manifests are a few hundred bytes; parsing
//   takes about 150 bytes of memory per value, so this bounds the parser to about 100 MB).
// A shape of rank 0 is refused as well: a scalar value is a param, and a scalar output has shape [1].
constexpr size_t kMaxRank = 32;
constexpr int64_t kMaxElements = int64_t{1} << 30;
constexpr int64_t kMaxCaseElements = int64_t{1} << 30;
constexpr uintmax_t kMaxManifestBytes = uintmax_t{1} << 20;
constexpr size_t kListedNames = 6;

// names as a list for a message, at most kListedNames of them.
std::string listing(const std::vector<std::string_view>& names) {
  std::string text = "[";
  for (size_t i = 0; i < names.size() && i < kListedNames; ++i) text += (i > 0 ? ", " : "") + quote(names[i]);
  if (names.size() > kListedNames) text += ", ... (" + std::to_string(names.size()) + " in all)";
  return text + "]";
}

std::vector<std::string_view> keys_of(const Value& object) {
  std::vector<std::string_view> keys;
  for (const Value& member : object.object) keys.push_back(member.key);
  return keys;
}

bool is_non_negative_integer(const Value& value) {
  return value.type == Value::Type::Integer && (value.integer ? *value.integer >= 0 : value.text.front() != '-');
}

bool is_file_name(const Value& value) {
  return value.type == Value::Type::String && value.text != "" && value.text != "." && value.text != ".." &&
         value.text.find('/') == std::string::npos && value.text.find('\0') == std::string::npos;
}

bool is_finite_number(const Value& value) {
  return value.type == Value::Type::Integer || (value.type == Value::Type::Real && std::isfinite(value.real));
}

class ManifestCheck {
 public:
  explicit ManifestCheck(std::string where) : where_(std::move(where)) {}

  [[noreturn]] void fail(const std::string& reason) const { throw Error(where_ + ": " + reason); }

  Shape shape(const std::string& what, const Value& value) const {
    if (value.type != Value::Type::Array) fail(what + " shape " + json::show(value) + " is not a list");
    if (value.array.size() > kMaxRank) {
      fail(what + " shape has rank " + std::to_string(value.array.size()) + ", beyond the runner's limit of rank " +
           std::to_string(kMaxRank));
    }
    if (!std::all_of(value.array.begin(), value.array.end(), is_non_negative_integer)) {
      fail(what + " shape " + json::show(value) + " is not a list of non-negative ints");
    }
    // Every dimension at most the limit, then their product, which a dimension of 0 makes 0 whatever the others.
    const bool over = std::any_of(value.array.begin(), value.array.end(), [](const Value& dimension) {
      return !dimension.integer || *dimension.integer > kMaxElements;
    });
    Shape shape;
    int64_t elements = 1;
    for (const Value& dimension : value.array) {
      if (over) break;
      shape.push_back(*dimension.integer);
    }
    for (const int64_t dimension : shape) elements = elements > kMaxElements ? elements : elements * dimension;
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) elements = 0;
    if (over || elements > kMaxElements) {
      fail(what + " shape " + json::show(value) + " has more than " + std::to_string(kMaxElements) +
           " elements (in a dimension or in all), beyond the runner's limit");
    }
    if (shape.empty()) {
      fail(what + " shape [] has rank 0: a scalar value is a param, and a scalar output has shape [1]");
    }
    return shape;
  }

  // The entries of manifest[section], each checked to have exactly keys, a tensor name and a shape.
  std::vector<std::pair<std::string, Shape>> tensors(const Value& manifest, std::string_view section,
                                                     const std::string_view (&keys)[3]) const {
    const Value& entries = *manifest.find(section);
    const std::string name(section);
    if (entries.type != Value::Type::Object) fail("\"" + name + "\" is not an object");
    std::vector<std::pair<std::string, Shape>> found;
    for (const Value& entry : entries.object) {
      const std::string& tensor = entry.key;
      if (!is_name(tensor)) fail(name + " " + quote(tensor) + " is not letters, digits and _");
      std::vector<std::string_view> entry_keys;
      if (entry.type == Value::Type::Object) entry_keys = keys_of(entry);
      std::sort(entry_keys.begin(), entry_keys.end());
      if (entry.type != Value::Type::Object || !std::equal(entry_keys.begin(), entry_keys.end(), keys, keys + 3)) {
        const std::string has = entry.type == Value::Type::Object ? listing(entry_keys) : json::show(entry);
        fail(name + " " + quote(tensor) + " has keys " + has + ", expected " +
             listing(std::vector<std::string_view>(keys, keys + 3)));
      }
      found.emplace_back(tensor, shape(name + " " + quote(tensor), *entry.find("shape")));
    }
    return found;
  }

 private:
  std::string where_;
};

}  // namespace

Case Case::read(const std::filesystem::path& dir, std::string_view op) {
  Case result;
  result.dir_ = dir;
  const ManifestCheck check(result.where());
  Value manifest;
  try {
    manifest = json::parse(read_file(dir / kManifestFile, kMaxManifestBytes));
  } catch (const json::ParseError& error) {
    check.fail("not JSON (" + std::string(error.what()) + ")");
  }
  if (manifest.type != Value::Type::Object) {
    check.fail("a JSON " + std::string(json::type_name(manifest)) + ", not an object");
  }

  std::vector<std::string_view> missing, unknown;
  for (const std::string_view key : kManifestKeys) {
    if (manifest.find(key) == nullptr) missing.push_back(key);
  }
  for (const Value& member : manifest.object) {
    if (std::find(std::begin(kManifestKeys), std::end(kManifestKeys), member.key) == std::end(kManifestKeys)) {
      unknown.push_back(member.key);
    }
  }
  if (!missing.empty() || !unknown.empty()) {
    std::string problems = missing.empty() ? "" : "missing keys " + listing(missing);
    if (!unknown.empty()) problems += (missing.empty() ? "" : ", ") + std::string("unknown keys ") + listing(unknown);
    check.fail(problems);
  }
  const auto key = [&manifest](std::string_view name) -> const Value& { return *manifest.find(name); };
  if (key("op").type != Value::Type::String || key("op").text != op) {
    check.fail("\"op\" is " + json::show(key("op")) + ", the run is for " + quote(op));
  }
  if (key("case").type != Value::Type::String || key("case").text.empty()) {
    check.fail("\"case\" is " + json::show(key("case")) + ", not a non-empty string");
  }
  if (!is_non_negative_integer(key("seed"))) {
    check.fail("\"seed\" is " + json::show(key("seed")) + ", not a non-negative int");
  }
  if (key("ref_commit").type != Value::Type::String) {
    check.fail("\"ref_commit\" is " + json::show(key("ref_commit")) + ", not a string");
  }
  if (key("layout").type != Value::Type::String || key("layout").text != kLayout) {
    check.fail("\"layout\" is " + json::show(key("layout")) + ", not " + quote(kLayout));
  }

  for (auto& [name, shape] : check.tensors(manifest, "inputs", kInputKeys)) {
    const Value& entry = *key("inputs").find(name);
    const Value& file = *entry.find("file");
    const Value& dtype = *entry.find("dtype");
    if (!is_file_name(file)) check.fail("inputs " + quote(name) + " file " + json::show(file) + " is not a file name");
    if (dtype.type != Value::Type::String || (dtype.text != "float32" && dtype.text != "int32")) {
      check.fail("inputs " + quote(name) + " dtype " + json::show(dtype) + " is not one of ['float32', 'int32']");
    }
    result.inputs_.push_back({name, file.text, dtype.text == "float32" ? Dtype::F32 : Dtype::I32, std::move(shape)});
  }
  auto expected = check.tensors(manifest, "expected", kExpectedKeys);
  if (expected.empty()) check.fail("\"expected\" is empty");
  for (auto& [name, shape] : expected) {
    const Value& entry = *key("expected").find(name);
    for (const char* file : {"fp64", "fp32"}) {
      if (!is_file_name(*entry.find(file))) {
        check.fail("expected " + quote(name) + " " + file + " " + json::show(*entry.find(file)) +
                   " is not a file name");
      }
    }
    for (const InputEntry& input : result.inputs_) {
      if (input.name == name && (input.dtype != Dtype::F32 || input.shape != shape)) {
        check.fail("in-place tensor " + quote(name) + " is input " + std::string(dtype_name(input.dtype)) + " " +
                   shape_text(input.shape) + " and output float32 " + shape_text(shape));
      }
    }
    result.expected_.push_back({name, entry.find("fp64")->text, entry.find("fp32")->text, std::move(shape)});
  }

  int64_t elements = 0;
  for (const InputEntry& entry : result.inputs_) elements += element_count(entry.shape);
  for (const ExpectedEntry& entry : result.expected_) elements += element_count(entry.shape);
  if (elements > kMaxCaseElements) {
    check.fail("the tensors have " + std::to_string(elements) + " elements in all, more than the runner's limit of " +
               std::to_string(kMaxCaseElements));
  }

  if (key("params").type != Value::Type::Object) check.fail("\"params\" is not an object");
  for (const Value& value : key("params").object) {
    const std::string& name = value.key;
    if (!is_finite_number(value))
      check.fail("params " + quote(name) + " is " + json::show(value) + ", not a finite number");
    const bool integer = value.type == Value::Type::Integer;
    result.params_.push_back(
        {name, integer, value.text, integer ? std::strtod(value.text.c_str(), nullptr) : value.real});
  }
  result.name_ = key("case").text;
  return result;
}

bool Case::in_place(std::string_view name) const {
  const auto named = [name](const auto& entry) { return entry.name == name; };
  return std::any_of(inputs_.begin(), inputs_.end(), named) && std::any_of(expected_.begin(), expected_.end(), named);
}

const Case::Param& Case::param(std::string_view name) const {
  for (const Param& param : params_) {
    if (param.name == name) return param;
  }
  throw Error(where() + ": params has no " + quote(name));
}

float Case::param_f32(std::string_view name) const {
  const Param& found = param(name);
  if (!(std::fabs(found.value) <= FLT_MAX)) {
    throw Error(where() + ": params " + quote(name) + " is " + found.text + ", beyond float32's range");
  }
  return static_cast<float>(found.value);
}

int64_t Case::param_i64(std::string_view name) const {
  const Param& found = param(name);
  int64_t value = 0;
  const char* end = found.text.data() + found.text.size();
  const auto [last, error] = std::from_chars(found.text.data(), end, value);
  if (!found.integer || error != std::errc() || last != end) {
    throw Error(where() + ": params " + quote(name) + " is " + found.text + ", not an integer within int64");
  }
  return value;
}

HostTensor Case::load_input(const InputEntry& entry) const {
  return read_npy(dir_ / entry.file, entry.dtype, entry.shape);
}

HostTensor Case::load_expected_fp32(const ExpectedEntry& entry) const {
  return read_npy(dir_ / entry.fp32, Dtype::F32, entry.shape);
}

std::string Case::where() const { return (dir_ / kManifestFile).string(); }

}  // namespace bk
