# The test of bk_tt_bad_registrations (bad_registrations.cpp), run by ctest as
#   cmake -D RUNNER=<path of bk_tt_bad_registrations> -P bad_registrations.cmake
# RUNNER is the launcher of a copy of the runner library. `list` must exit 1 with nothing on stdout and, on stderr,
# exactly one error line per bad registration, each matching one of the patterns below. `list` opens no device.

set(_prefix "bk_tt: error: registration ")
set(_at " at bad_registrations\\.cpp:[0-9]+: ")
set(_patterns
  # the rules of every runner
  "op00_saxpy twice${_at}registered twice, also at bad_registrations\\.cpp:[0-9]+$"
  "op99_unknown naive${_at}op op99_unknown is not in ops\\.def$"
  "op05_col2im naive${_at}op op05_col2im is in ops\\.def without this runner's backend$"
  "op01_relu_fwd stub${_at}variant name stub is reserved "
  "op01_relu_fwd passthrough${_at}variant name passthrough is reserved "
  "op01_relu_fwd passthrough_bf16${_at}variant name passthrough_bf16 is reserved "
  "op01_relu_fwd zeros${_at}variant name zeros is reserved "
  "op02_softmax_ce no_precision${_at}\\.precision is missing "
  "op02_softmax_ce no_determinism${_at}\\.deterministic is missing "
  "op02_softmax_ce no_build${_at}the build function is missing "
  # the TT fields
  "op03_bn_fwd no_math_fidelity${_at}\\.math_fidelity is missing "
  "op03_bn_fwd math_fidelity_invalid${_at}\\.math_fidelity is Invalid, not LoFi, HiFi2, HiFi3 or HiFi4$"
  "op03_bn_fwd no_format${_at}\\.format is missing "
  "op03_bn_fwd format_bfp8${_at}\\.format is Bfp8_b, not Float32 or Float16_b "
  "op03_bn_fwd formats_bfp8${_at}\\.formats gives 'x' the format Bfp8_b, not Float32 or Float16_b "
  "op03_bn_fwd precision_fp32_all_bf16${_at}\\.precision is \"fp32\", not \"bf16\": every float32 tensor is Float16_b "
  "op03_bn_fwd precision_bf16_all_fp32${_at}\\.precision is \"bf16\", not \"fp32\": no tensor is Float16_b "
  "op03_bn_fwd precision_fp32_one_bf16${_at}\\.precision is \"fp32\", not \"bf16\": \\.formats gives x Float16_b "
  "op03_bn_fwd precision_tf32${_at}\\.precision is \"tf32\", not \"bf16\" or \"fp32\" "
  "op03_bn_bwd formats_bad_name${_at}\\.formats: tensor name 'd-x' is not letters, digits and _$"
  "op03_bn_bwd formats_twice${_at}\\.formats gives tensor x twice$"
  "op03_bn_bwd padding_bad_name${_at}\\.padding: tensor name 'x\\.0' is not letters, digits and _$"
  "op03_bn_bwd padding_twice${_at}\\.padding gives tensor x twice$"
  "op02_softmax_ce padding_nan${_at}\\.padding of x is NaN "
  "op02_softmax_ce padding_not_bf16${_at}\\.padding of x, 1\\.00390625, is not exact in Float16_b, the format \\.formats gives it$"
  "op02_softmax_ce padding_not_int32${_at}\\.padding of t, 0\\.5, is not exact in Int32, the format \\.formats gives it$"
  "op02_softmax_ce padding_neither${_at}\\.padding of x, 0\\.1, is exact neither in Float16_b ")

execute_process(COMMAND "${RUNNER}" list RESULT_VARIABLE _code OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
set(_failures "")
if(NOT _code STREQUAL "1")
  string(APPEND _failures "exit ${_code}, not 1\n")
endif()
if(NOT _stdout STREQUAL "")
  string(APPEND _failures "stdout is not empty\n")
endif()

# The lines as a CMake list: a ";" in a line would split it, so it is matched as "," instead.
string(REGEX REPLACE "\n$" "" _stderr_lines "${_stderr}")
string(REPLACE ";" "," _stderr_lines "${_stderr_lines}")
string(REPLACE "\n" ";" _stderr_lines "${_stderr_lines}")
list(LENGTH _patterns _wanted)
list(LENGTH _stderr_lines _found)
if(NOT _found EQUAL _wanted)
  string(APPEND _failures "${_found} stderr lines, not ${_wanted}\n")
endif()
foreach(_pattern IN LISTS _patterns)
  set(_matches 0)
  foreach(_line IN LISTS _stderr_lines)
    if(_line MATCHES "^${_prefix}${_pattern}")
      math(EXPR _matches "${_matches} + 1")
    endif()
  endforeach()
  if(NOT _matches EQUAL 1)
    string(APPEND _failures "${_matches} stderr lines match '${_pattern}', not 1\n")
  endif()
endforeach()

if(_failures)
  message(FATAL_ERROR "${RUNNER} list:\n${_failures}stderr:\n${_stderr}")
endif()
message(STATUS "${RUNNER} list: exit 1, one error line per bad registration (${_wanted})")
