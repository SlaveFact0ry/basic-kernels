# The test of the launcher's environment (launcher.cpp; backends/tt/op.h lists it), run by ctest as
#   cmake -D LAUNCHER=<bk_tt_launch_probe> -D ROOT=<checkout> -D CACHE_DIR=<cache> -D RUNTIME_DIR=<runtime directory>
#         -D SCRATCH=<a directory it may empty> -P launch_environment.cmake
# The launcher's runner is the probe (env_probe.cpp), which prints its arguments and the variables it was given.
# Before each run every variable is set to another value (TT_METAL_RUNTIME_ROOT unset), so that the test sees the
# launcher set or overwrite each one. A run's profiler paths are its process's directory under the runtime directory
# (the runner moves them to --out when the run ends well, backends/tt/run_files.h); --out is not created.

file(REMOVE_RECURSE "${SCRATCH}")
file(MAKE_DIRECTORY "${SCRATCH}")
file(REAL_PATH "${SCRATCH}" _scratch)
set(_failures "")

# Runs the launcher in SCRATCH with the variables of _with set as well, then compares its stdout with the probe's
# output for the arguments ARGN, given the profiler directory and the runtime root the launcher must set.
function(check_launch name profiler root)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env --unset=TT_METAL_RUNTIME_ROOT --unset=TT_METAL_TDP_LIMIT_WATTS
            TRACY_ONLY_LOCALHOST=0 TRACY_NO_SYS_TRACE=0 TT_METAL_CACHE=elsewhere TT_METAL_INSPECTOR=1
            TT_METAL_INSPECTOR_RPC=1 TMPDIR=elsewhere TT_METAL_PROFILER_DIR=elsewhere TT_METAL_LOGS_PATH=elsewhere
            TT_LOGGER_FILE=elsewhere TT_METAL_SHM_TRACKING_DISABLED=0 OMPI_MCA_btl=tcp OMPI_MCA_shmem=posix
            HWLOC_COMPONENTS=opencl ${_with}
            "${LAUNCHER}" ${ARGN}
    WORKING_DIRECTORY "${_scratch}"
    RESULT_VARIABLE _code OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  # The probe's process id (the launcher's own: it loads the probe), in a run's profiler directory (@PID@).
  string(REGEX MATCH "^pid ([0-9]+)\n" _pid_line "${_stdout}")
  string(REPLACE "@PID@" "${CMAKE_MATCH_1}" profiler "${profiler}")
  set(_wanted "${_pid_line}")
  foreach(_arg IN LISTS ARGN)
    string(APPEND _wanted "arg ${_arg}\n")
  endforeach()
  string(APPEND _wanted
    "TRACY_ONLY_LOCALHOST=1\n"
    "TRACY_NO_SYS_TRACE=1\n"
    "TT_METAL_CACHE=${CACHE_DIR}\n"
    "TT_METAL_INSPECTOR=0\n"
    "TT_METAL_INSPECTOR_RPC=0\n"
    "TMPDIR=${RUNTIME_DIR}/tmp\n"
    "TT_METAL_PROFILER_DIR=${profiler}\n"
    "TT_METAL_LOGS_PATH=${profiler}/logs\n"
    "TT_LOGGER_FILE=${RUNTIME_DIR}/logs/tt_metal.log\n"
    "TT_METAL_SHM_TRACKING_DISABLED=1\n"
    "OMPI_MCA_btl=self\n"
    "OMPI_MCA_shmem=mmap\n"
    "HWLOC_COMPONENTS=-gl,-opencl\n"
    "TT_METAL_RUNTIME_ROOT=${root}\n")
  if(NOT _code STREQUAL "0" OR NOT _stdout STREQUAL _wanted OR NOT _stderr STREQUAL "")
    string(APPEND _failures "${name}: exit ${_code}\nstdout:\n${_stdout}wanted:\n${_wanted}stderr:\n${_stderr}\n")
  endif()
  set(_failures "${_failures}" PARENT_SCOPE)
endfunction()

set(_with "")
check_launch("list" "${RUNTIME_DIR}/profiler" "${ROOT}" list)
check_launch("describe" "${RUNTIME_DIR}/profiler" "${ROOT}" describe op01_relu_fwd --variant stub)
check_launch("run, --out relative" "${RUNTIME_DIR}/runs/@PID@/tt_profiler" "${ROOT}"
             run op01_relu_fwd --variant stub --case no-case --out relative/out)
check_launch("run, --out=absolute" "${RUNTIME_DIR}/runs/@PID@/tt_profiler" "${ROOT}"
             run op01_relu_fwd --variant stub --case no-case "--out=${_scratch}/absolute")
# The root, given as another path of the same directory, is kept as given.
set(_with "TT_METAL_RUNTIME_ROOT=${ROOT}/.")
check_launch("list, TT_METAL_RUNTIME_ROOT the checkout" "${RUNTIME_DIR}/profiler" "${ROOT}/." list)

if(NOT IS_DIRECTORY "${RUNTIME_DIR}/tmp")
  string(APPEND _failures "the temporary directory ${RUNTIME_DIR}/tmp was not created\n")
endif()
file(GLOB _created LIST_DIRECTORIES true RELATIVE "${_scratch}" "${_scratch}/*")
if(_created)
  string(APPEND _failures "the launcher created in its working directory: ${_created}\n")
endif()

if(_failures)
  message(FATAL_ERROR "${LAUNCHER}:\n${_failures}")
endif()
message(STATUS "${LAUNCHER}: every variable set as op.h lists it, nothing created under --out")
