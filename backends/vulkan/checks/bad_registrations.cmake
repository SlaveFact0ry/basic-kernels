# The test of bk_vk_bad_registrations (bad_registrations.cpp), run by ctest as
#   cmake -D RUNNER=<path of bk_vk_bad_registrations> -P bad_registrations.cmake
# `list` must exit 1 with nothing on stdout and, on stderr, exactly one error line per bad registration, each
# matching one of the patterns below. `list` opens no device.

set(_prefix "bk_vk: error: registration ")
set(_at " at bad_registrations\\.cpp:[0-9]+: ")
set(_patterns
  "op00_saxpy twice${_at}registered twice, also at bad_registrations\\.cpp:[0-9]+$"
  "op99_unknown naive${_at}op op99_unknown is not in ops\\.def$"
  "op01_relu_fwd stub${_at}variant name stub is reserved "
  "op01_relu_fwd passthrough${_at}variant name passthrough is reserved "
  "op01_relu_fwd passthrough_bf16${_at}variant name passthrough_bf16 is reserved "
  "op01_relu_fwd zeros${_at}variant name zeros is reserved "
  "op02_softmax_ce no_precision${_at}\\.precision is missing "
  "op02_softmax_ce no_determinism${_at}\\.deterministic is missing "
  "op02_softmax_ce no_run${_at}the run function is missing ")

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
message(STATUS "${RUNNER} list: exit 1, one error line per bad registration")
