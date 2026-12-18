# The test of bad_variant_name.cpp, run by ctest as
#   cmake -D BUILD_DIR=<build directory> -D TARGET=bk_tt_bad_variant_name -P bad_variant_name.cmake
# Building the target must fail with exactly one compile error: the registration macro's static_assert, which
# states the naming rule. The messages are clang's (the presets' C++ compiler, clang++-20).

execute_process(COMMAND "${CMAKE_COMMAND}" --build "${BUILD_DIR}" --target "${TARGET}"
                RESULT_VARIABLE _code OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
set(_failures "")
if(_code EQUAL 0)
  string(APPEND _failures "the build succeeded\n")
endif()
if(NOT _output MATCHES "error: static assertion failed[^\n]*: the op and the variant of a registration are names of letters, digits and _")
  string(APPEND _failures "no error states the naming rule\n")
endif()
string(REGEX MATCHALL "error: " _errors "${_output}")
list(LENGTH _errors _error_count)
if(NOT _output MATCHES "\n1 error generated\\." OR NOT _error_count EQUAL 1)
  string(APPEND _failures "not exactly one compile error (${_error_count} lines with \"error: \")\n")
endif()
if(_failures)
  message(FATAL_ERROR "cmake --build ${BUILD_DIR} --target ${TARGET}:\n${_failures}output:\n${_output}")
endif()
message(STATUS "${TARGET}: one compile error, the naming rule")
