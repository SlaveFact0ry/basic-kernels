# A check of one compiled shader, run by ctest as
#   cmake -D MODULE=<path of <name>.spv> -D VERSION_WORD=<0x...> -P spirv_version.cmake
# The module must start with the SPIR-V magic number 0x07230203 and carry, as its second 32-bit word, the version
# word that the shader rule asks glslc for (cmake/BkShaders.cmake). glslc writes the words little-endian.

if(NOT EXISTS "${MODULE}")
  message(FATAL_ERROR "${MODULE} does not exist: build the shaders first (cmake --build --preset vulkan)")
endif()

# The first two words, as 0x%08x.
file(READ "${MODULE}" _bytes LIMIT 8 HEX)
string(LENGTH "${_bytes}" _digits)
if(_digits LESS 16)
  message(FATAL_ERROR "${MODULE}: shorter than two 32-bit words, not a SPIR-V module")
endif()
set(_words "")
foreach(_offset IN ITEMS 0 8)
  set(_word "")
  foreach(_byte IN ITEMS 3 2 1 0)
    math(EXPR _position "${_offset} + 2 * ${_byte}")
    string(SUBSTRING "${_bytes}" ${_position} 2 _hex)
    string(APPEND _word "${_hex}")
  endforeach()
  list(APPEND _words "0x${_word}")
endforeach()
list(GET _words 0 _magic)
list(GET _words 1 _version)

string(TOLOWER "${VERSION_WORD}" _expected)
set(_failures "")
if(NOT _magic STREQUAL "0x07230203")
  string(APPEND _failures "first word ${_magic}, not the SPIR-V magic number 0x07230203\n")
endif()
if(NOT _version STREQUAL _expected)
  string(APPEND _failures "version word ${_version}, not ${_expected}\n")
endif()
if(_failures)
  message(FATAL_ERROR "${MODULE}:\n${_failures}")
endif()
message(STATUS "${MODULE}: SPIR-V magic number, version word ${_version}")
