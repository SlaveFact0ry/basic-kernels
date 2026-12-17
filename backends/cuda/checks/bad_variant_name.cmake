# The test of bad_variant_name.cu, run by ctest as
#   cmake -D BUILD_DIR=<build directory> -D TARGET=bk_cuda_bad_variant_name -P bad_variant_name.cmake
# Building the target must fail with exactly one compile error: the registration macro's static_assert, which
# states the naming rule.

execute_process(COMMAND "${CMAKE_COMMAND}" --build "${BUILD_DIR}" --target "${TARGET}"
                RESULT_VARIABLE _code OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
set(_failures "")
if(_code EQUAL 0)
  string(APPEND _failures "the build succeeded\n")
endif()
if(NOT _output MATCHES "error: static assertion failed with \"the op and the variant of a registration are names of letters, digits and _")
  string(APPEND _failures "no error states the naming rule\n")
endif()
if(NOT _output MATCHES "\n1 error detected in the compilation of [^\n]*bad_variant_name\\.cu")
  string(APPEND _failures "not exactly one compile error\n")
endif()
if(_failures)
  message(FATAL_ERROR "cmake --build ${BUILD_DIR} --target ${TARGET}:\n${_failures}output:\n${_output}")
endif()
message(STATUS "${TARGET}: one compile error, the naming rule")
