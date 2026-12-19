# A test of a launcher's refusals (launcher.cpp), run by ctest as
#   cmake -D LAUNCHER=<launcher> [-D SET=<NAME>=<value>] -D SAYS=<regular expression> -P launch_refused.cmake
# `list`, with TT_METAL_TDP_LIMIT_WATTS and TT_METAL_RUNTIME_ROOT unset and then SET set, must exit 1 with nothing on
# stdout (the probe library that the launcher would load prints its arguments) and "bk_tt: error: " followed by a match of SAYS
# as the last line of stderr.

set(_set "")
if(DEFINED SET)
  set(_set "${SET}")
endif()
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --unset=TT_METAL_TDP_LIMIT_WATTS --unset=TT_METAL_RUNTIME_ROOT ${_set}
          "${LAUNCHER}" list
  RESULT_VARIABLE _code OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
string(REGEX REPLACE "\n$" "" _last "${_stderr}")
string(REGEX REPLACE "^.*\n" "" _last "${_last}")
set(_failures "")
if(NOT _code STREQUAL "1")
  string(APPEND _failures "exit ${_code}, not 1\n")
endif()
if(NOT _stdout STREQUAL "")
  string(APPEND _failures "stdout is not empty: the runner was started\n")
endif()
if(NOT _last MATCHES "^bk_tt: error: .*${SAYS}")
  string(APPEND _failures "the last line of stderr does not match 'bk_tt: error: .*${SAYS}'\n")
endif()
if(_failures)
  message(FATAL_ERROR "${_set} ${LAUNCHER} list:\n${_failures}stdout:\n${_stdout}stderr:\n${_stderr}")
endif()
message(STATUS "${_set} ${LAUNCHER} list: exit 1, the runner not started: ${_last}")
