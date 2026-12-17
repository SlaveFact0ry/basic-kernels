# The check of the saxpy shader's interface, run by ctest as
#   cmake -D SPIRV_DIS=<path of spirv-dis, or ...-NOTFOUND> -D MODULE=<path of op00_saxpy_naive.spv>
#         -P saxpy_interface.cmake
# host/op00_saxpy_naive.cpp relies on what shaders/op00_saxpy_naive.comp declares. The module, disassembled by
# spirv-dis from the same directory as glslc (cmake/BkShaders.cmake) with raw ids, must have:
#   - a GLCompute entry point "main";
#   - a workgroup size from the WorkgroupSize built-in, (x, 1, 1), x a 32-bit unsigned specialisation constant with
#     id 0, and no other specialisation constant;
#   - exactly two descriptors, bindings 0 and 1 of set 0, each a storage buffer block of one runtime array of
#     32-bit floats: binding 0 (x) not writable, binding 1 (y, in place) readable and writable;
#   - one push-constant block {uint n at offset 0, float a at offset 4}.

if(NOT SPIRV_DIS)
  message(FATAL_ERROR
    "spirv-dis was not found next to glslc (cmake/BkShaders.cmake looks only there, so that it comes from the same "
    "Vulkan SDK), so ${MODULE} cannot be checked. The Vulkan SDK's bin/ has it; configure again once it is there.")
endif()
if(NOT EXISTS "${MODULE}")
  message(FATAL_ERROR "${MODULE} does not exist: build the shaders first (cmake --build --preset vulkan)")
endif()

execute_process(COMMAND "${SPIRV_DIS}" --raw-id --no-header --no-indent --no-color "${MODULE}"
                RESULT_VARIABLE _code OUTPUT_VARIABLE _dis ERROR_VARIABLE _error)
if(NOT _code EQUAL 0)
  message(FATAL_ERROR "spirv-dis ${MODULE}: exit ${_code}\n${_error}")
endif()
# One instruction per line; the newlines around the text let every line be matched as "\n<line>\n".
set(_dis "\n${_dis}\n")

# _match(<id> <regex>): sets _matched to TRUE, and CMAKE_MATCH_<n> to the groups, when the instruction that defines
# %<id> (the text after "%<id> = ") matches <regex>; else sets _matched to FALSE.
macro(_match id regex)
  set(_matched FALSE)
  if(_dis MATCHES "\n%${id} = ([^\n]*)")
    set(_definition "${CMAKE_MATCH_1}")
    if(_definition MATCHES "${regex}")
      set(_matched TRUE)
    endif()
  endif()
endmacro()

set(_failures "")

if(NOT _dis MATCHES "\nOpEntryPoint GLCompute %[0-9]+ \"main\"")
  string(APPEND _failures "no GLCompute entry point \"main\"\n")
endif()

# The workgroup size and the specialisation constant.
set(_x "")
if(_dis MATCHES "\nOpDecorate %([0-9]+) BuiltIn WorkgroupSize\n")
  _match("${CMAKE_MATCH_1}" "^OpSpecConstantComposite %[0-9]+ %([0-9]+) %([0-9]+) %([0-9]+)$")
  if(_matched)
    set(_x "${CMAKE_MATCH_1}")
    set(_y "${CMAKE_MATCH_2}")
    set(_z "${CMAKE_MATCH_3}")
  endif()
endif()
if(_x STREQUAL "")
  string(APPEND _failures "no WorkgroupSize built-in that is a specialisation-constant composite\n")
else()
  _match("${_x}" "^OpSpecConstant %([0-9]+) [0-9]+$")
  if(_matched)
    _match("${CMAKE_MATCH_1}" "^OpTypeInt 32 0$")
  endif()
  if(NOT _matched)
    string(APPEND _failures "the workgroup size's x is not a 32-bit unsigned specialisation constant\n")
  endif()
  if(NOT _dis MATCHES "\nOpDecorate %${_x} SpecId 0\n")
    string(APPEND _failures "the workgroup size's x does not have the specialisation constant id 0\n")
  endif()
  foreach(_component IN ITEMS "${_y}" "${_z}")
    _match("${_component}" "^OpConstant %[0-9]+ 1$")
    if(NOT _matched)
      string(APPEND _failures "the workgroup size's y or z is not the constant 1\n")
    endif()
  endforeach()
endif()
string(REGEX MATCHALL "\nOpDecorate %[0-9]+ SpecId [0-9]+" _spec_ids "${_dis}")
list(LENGTH _spec_ids _spec_count)
if(NOT _spec_count EQUAL 1)
  string(APPEND _failures "${_spec_count} specialisation constants, not 1\n")
endif()

# The descriptors.
string(REGEX MATCHALL "\nOpDecorate %[0-9]+ Binding [0-9]+" _bindings "${_dis}")
list(LENGTH _bindings _binding_count)
if(NOT _binding_count EQUAL 2)
  string(APPEND _failures "${_binding_count} descriptor bindings, not 2\n")
endif()
foreach(_binding IN ITEMS 0 1)
  if(NOT _dis MATCHES "\nOpDecorate %([0-9]+) Binding ${_binding}\n")
    string(APPEND _failures "no binding ${_binding}\n")
    continue()
  endif()
  set(_variable "${CMAKE_MATCH_1}")
  if(NOT _dis MATCHES "\nOpDecorate %${_variable} DescriptorSet 0\n")
    string(APPEND _failures "binding ${_binding} is not in set 0\n")
  endif()

  # variable -> pointer to a Block struct -> one runtime array -> 32-bit float
  set(_block "")
  _match("${_variable}" "^OpVariable %([0-9]+) StorageBuffer$")
  if(_matched)
    _match("${CMAKE_MATCH_1}" "^OpTypePointer StorageBuffer %([0-9]+)$")
    if(_matched)
      set(_block "${CMAKE_MATCH_1}")
    endif()
  endif()
  set(_float_array FALSE)
  if(NOT _block STREQUAL "" AND _dis MATCHES "\nOpDecorate %${_block} Block\n")
    _match("${_block}" "^OpTypeStruct %([0-9]+)$")
    if(_matched)
      _match("${CMAKE_MATCH_1}" "^OpTypeRuntimeArray %([0-9]+)$")
      if(_matched)
        _match("${CMAKE_MATCH_1}" "^OpTypeFloat 32$")
        set(_float_array "${_matched}")
      endif()
    endif()
  endif()
  if(NOT _float_array)
    string(APPEND _failures
           "binding ${_binding} is not a storage buffer block of one runtime array of 32-bit floats\n")
  endif()

  # Access: NonWritable or NonReadable, on the variable or on the block's member.
  foreach(_access IN ITEMS NonWritable NonReadable)
    set(_has_${_access} FALSE)
    if(_dis MATCHES "\nOpDecorate %${_variable} ${_access}\n")
      set(_has_${_access} TRUE)
    elseif(NOT _block STREQUAL "" AND _dis MATCHES "\nOpMemberDecorate %${_block} 0 ${_access}\n")
      set(_has_${_access} TRUE)
    endif()
  endforeach()
  if(_binding EQUAL 0 AND (NOT _has_NonWritable OR _has_NonReadable))
    string(APPEND _failures "binding 0 (x) is not read-only\n")
  endif()
  if(_binding EQUAL 1 AND (_has_NonWritable OR _has_NonReadable))
    string(APPEND _failures "binding 1 (y, in place) is not readable and writable\n")
  endif()
endforeach()

# The push constants.
string(REGEX MATCHALL "\n%[0-9]+ = OpVariable %[0-9]+ PushConstant" _push_variables "${_dis}")
list(LENGTH _push_variables _push_count)
set(_push_ok FALSE)
if(_push_count EQUAL 1 AND _dis MATCHES "\n%[0-9]+ = OpVariable %([0-9]+) PushConstant\n")
  _match("${CMAKE_MATCH_1}" "^OpTypePointer PushConstant %([0-9]+)$")
  if(_matched)
    set(_push "${CMAKE_MATCH_1}")
    _match("${_push}" "^OpTypeStruct %([0-9]+) %([0-9]+)$")
    if(_matched)
      set(_n_type "${CMAKE_MATCH_1}")
      set(_a_type "${CMAKE_MATCH_2}")
      _match("${_n_type}" "^OpTypeInt 32 0$")
      set(_n_ok "${_matched}")
      _match("${_a_type}" "^OpTypeFloat 32$")
      if(_n_ok AND _matched AND _dis MATCHES "\nOpMemberDecorate %${_push} 0 Offset 0\n"
         AND _dis MATCHES "\nOpMemberDecorate %${_push} 1 Offset 4\n")
        set(_push_ok TRUE)
      endif()
    endif()
  endif()
endif()
if(NOT _push_ok)
  string(APPEND _failures
         "not one push-constant block {uint n at offset 0, float a at offset 4} (${_push_count} blocks)\n")
endif()

if(_failures)
  message(FATAL_ERROR "${MODULE}:\n${_failures}spirv-dis --raw-id:${_dis}")
endif()
message(STATUS "${MODULE}: workgroup size (specialisation constant 0, 1, 1); set 0 binding 0 x (read-only) and "
               "binding 1 y (read-write), float arrays; push constants {uint n at 0, float a at 4}")
