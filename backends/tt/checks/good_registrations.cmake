# The test of bk_tt_good_registrations (good_registrations.cpp), run by ctest as
#   cmake -D RUNNER=<path of bk_tt_good_registrations> -P good_registrations.cmake
# RUNNER is the launcher of a copy of the runner library. `list` exits 0 and lists the nondeterministic variant nondet;
# `describe <op> --variant <v>` prints exactly the fields registered (backends/tt/op.h), the defaults included, and the
# argument-less `describe` prints the same lines after "<op> <variant> ", one per key. Neither opens a device.

set(_failures "")

execute_process(COMMAND "${RUNNER}" list RESULT_VARIABLE _code OUTPUT_VARIABLE _list ERROR_VARIABLE _stderr)
if(NOT _code STREQUAL "0" OR NOT _stderr STREQUAL "")
  string(APPEND _failures "list: exit ${_code}\nstderr:\n${_stderr}\n")
endif()
if(NOT _list MATCHES "(^|\n)op03_bn_fwd nondet kernel fp32 nondet\n")
  string(APPEND _failures "list has no line 'op03_bn_fwd nondet kernel fp32 nondet':\n${_list}\n")
endif()

execute_process(COMMAND "${RUNNER}" describe RESULT_VARIABLE _code OUTPUT_VARIABLE _all ERROR_VARIABLE _stderr)
if(NOT _code STREQUAL "0" OR NOT _stderr STREQUAL "")
  string(APPEND _failures "describe: exit ${_code}\nstderr:\n${_stderr}\n")
endif()

# check_description(<op> <variant> <line>...): the variant's description is exactly these lines, alone and within the
# argument-less describe.
function(check_description op variant)
  set(_wanted "")
  set(_prefixed "")
  foreach(_line IN LISTS ARGN)
    string(APPEND _wanted "${_line}\n")
    string(APPEND _prefixed "${op} ${variant} ${_line}\n")
  endforeach()
  execute_process(COMMAND "${RUNNER}" describe ${op} --variant ${variant}
                  RESULT_VARIABLE _code OUTPUT_VARIABLE _one ERROR_VARIABLE _stderr)
  if(NOT _code STREQUAL "0" OR NOT _one STREQUAL _wanted OR NOT _stderr STREQUAL "")
    string(APPEND _failures "describe ${op} --variant ${variant}: exit ${_code}\nstdout:\n${_one}wanted:\n${_wanted}"
                            "stderr:\n${_stderr}\n")
  endif()
  string(FIND "${_all}" "${_prefixed}" _at)
  if(_at EQUAL -1)
    string(APPEND _failures "describe (all) lacks the lines\n${_prefixed}\n")
  endif()
  set(_failures "${_failures}" PARENT_SCOPE)
endfunction()

check_description(op01_relu_fwd flat_neg_inf
  "kind: kernel" "math_fidelity: HiFi2" "format: Float16_b" "view: flat" "padding.x: -inf")
check_description(op02_softmax_ce labels
  "kind: kernel" "math_fidelity: LoFi" "format: Float32" "format.t: Int32" "format.dx: Float16_b" "view: last_two"
  "padding.t: -1" "padding.x: 0.5")
check_description(op01_adam state_fp32
  "kind: kernel" "math_fidelity: HiFi4" "format: Float16_b" "format.m: Float32" "format.v: Float32" "view: last_two"
  "padding.m: 0.10000000149011612" "padding.p: inf")
check_description(op03_bn_fwd nondet
  "kind: kernel" "math_fidelity: HiFi3" "format: Float32" "view: last_two")

if(_failures)
  message(FATAL_ERROR "${RUNNER}:\n${_failures}")
endif()
message(STATUS "${RUNNER}: list and describe give the registered fields (view: flat, padding.x: -inf among them)")
