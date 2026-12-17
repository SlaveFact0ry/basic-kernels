# BkShaders.cmake: the GLSL compute shaders of bk_vk, compiled to SPIR-V by glslc.
#
# The top-level CMakeLists.txt includes this file when BK_VULKAN is ON. It finds the tools and defines
# bk_add_shader_target(), which backends/vulkan/CMakeLists.txt calls for backends/vulkan/shaders/.
#
# glslc comes from the Vulkan SDK (Ubuntu 22.04 has no glslc package) and is found in one of two ways:
#   - the environment variable VULKAN_SDK: the SDK directory for this machine's architecture, the one whose bin/
#     holds glslc (<sdk>/<version>/x86_64 in the Linux tarball); or
#   - the cache variable Vulkan_GLSLC_EXECUTABLE: the path of glslc.
# As FindVulkan does, a glslc on PATH is found too. The path found is kept in the build directory's cache, so
# VULKAN_SDK matters only until glslc is found; to switch to another glslc, use a fresh build directory or set
# Vulkan_GLSLC_EXECUTABLE.
#
# The Vulkan headers and loader of bk_vk's C++ code are the system's (Ubuntu 22.04: libvulkan-dev), whether or not
# VULKAN_SDK is set, so that the SDK given for glslc does not change what the runner compiles and links against.
# FindVulkan alone takes the headers from VULKAN_SDK too, and the loader from the system when the SDK keeps it
# outside <sdk>/lib, as the Linux tarball does: headers of one version with a loader of another. They are looked
# up here first, in the system locations only; -DVulkan_INCLUDE_DIR=... and -DVulkan_LIBRARY=... choose others.

# glslc, looked up as FindVulkan looks it up (VULKAN_SDK's bin/, then the default paths), but before it, so that a
# missing glslc stops with the ways to provide it rather than with FindVulkan's "missing: glslc".
set(_bk_glslc_hints "")
if(NOT "$ENV{VULKAN_SDK}" STREQUAL "")
  set(_bk_glslc_hints "$ENV{VULKAN_SDK}/bin")
endif()
find_program(Vulkan_GLSLC_EXECUTABLE NAMES glslc HINTS ${_bk_glslc_hints})
mark_as_advanced(Vulkan_GLSLC_EXECUTABLE)
if(NOT Vulkan_GLSLC_EXECUTABLE)
  if("$ENV{VULKAN_SDK}" STREQUAL "")
    set(_bk_sdk_state "the environment variable VULKAN_SDK is not set")
  else()
    set(_bk_sdk_state "VULKAN_SDK is $ENV{VULKAN_SDK}, which has no bin/glslc")
  endif()
  message(FATAL_ERROR
    "BK_VULKAN=ON needs glslc, the Vulkan SDK's GLSL to SPIR-V compiler, to compile backends/vulkan/shaders/, and "
    "none was found: ${_bk_sdk_state}, and there is no glslc on PATH. Provide it in one of two ways, then configure "
    "again:\n"
    "  - set the environment variable VULKAN_SDK to the Vulkan SDK directory for this machine's architecture, the "
    "one whose bin/ holds glslc (<sdk>/<version>/x86_64 in the Linux tarball); or\n"
    "  - pass -DVulkan_GLSLC_EXECUTABLE=<path of glslc>.\n"
    "Ubuntu 22.04's packages have no glslc; the LunarG Vulkan SDK for Linux has it.")
endif()

execute_process(COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --version
                RESULT_VARIABLE _bk_glslc_code OUTPUT_VARIABLE _bk_glslc_output ERROR_VARIABLE _bk_glslc_output)
if(NOT _bk_glslc_code EQUAL 0)
  message(FATAL_ERROR
    "Vulkan_GLSLC_EXECUTABLE is ${Vulkan_GLSLC_EXECUTABLE}, which does not run as glslc: `--version` returned "
    "\"${_bk_glslc_code}\". Set it to the path of glslc, or clear it and set VULKAN_SDK.\n${_bk_glslc_output}")
endif()
string(REGEX MATCH "^[^\n]*" _bk_glslc_version "${_bk_glslc_output}")

# The headers and loader, in the system locations only: not in VULKAN_SDK (FindVulkan's hints, unused once these
# are found), nor in the prefixes that PATH and the environment variable CMAKE_PREFIX_PATH add, which the SDK's
# setup-env.sh points at the SDK.
find_path(Vulkan_INCLUDE_DIR NAMES vulkan/vulkan.h NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH)
find_library(Vulkan_LIBRARY NAMES vulkan NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH)
if(NOT Vulkan_INCLUDE_DIR OR NOT Vulkan_LIBRARY)
  message(FATAL_ERROR
    "BK_VULKAN=ON compiles bk_vk against the system's Vulkan headers and loader (vulkan/vulkan.h and libvulkan), "
    "and they were not found (Vulkan_INCLUDE_DIR: ${Vulkan_INCLUDE_DIR}, Vulkan_LIBRARY: ${Vulkan_LIBRARY}). On "
    "Ubuntu they are the package libvulkan-dev; or pass -DVulkan_INCLUDE_DIR=... and -DVulkan_LIBRARY=....")
endif()

find_package(Vulkan 1.3 REQUIRED COMPONENTS glslc)
message(STATUS "BkShaders: glslc ${Vulkan_GLSLC_EXECUTABLE} (${_bk_glslc_version})")
message(STATUS "BkShaders: bk_vk's Vulkan headers ${Vulkan_INCLUDE_DIR} (version ${Vulkan_VERSION}) and loader "
               "${Vulkan_LIBRARY}")

# spirv-val and spirv-dis, next to glslc (the same SDK), for the ctest checks of the compiled shaders
# (backends/vulkan/CMakeLists.txt). The build does not need them; a check whose tool is missing fails and says so.
get_filename_component(_bk_glslc_dir "${Vulkan_GLSLC_EXECUTABLE}" DIRECTORY)
find_program(BK_SPIRV_VAL_EXECUTABLE NAMES spirv-val HINTS "${_bk_glslc_dir}" NO_DEFAULT_PATH NO_CACHE)
find_program(BK_SPIRV_DIS_EXECUTABLE NAMES spirv-dis HINTS "${_bk_glslc_dir}" NO_DEFAULT_PATH NO_CACHE)
if(BK_SPIRV_VAL_EXECUTABLE AND BK_SPIRV_DIS_EXECUTABLE)
  message(STATUS "BkShaders: for the ctest checks, ${BK_SPIRV_VAL_EXECUTABLE} and ${BK_SPIRV_DIS_EXECUTABLE}")
else()
  message(STATUS "BkShaders: spirv-val or spirv-dis is not next to glslc, in ${_bk_glslc_dir} "
                 "(${BK_SPIRV_VAL_EXECUTABLE}, ${BK_SPIRV_DIS_EXECUTABLE}); the ctest checks that use them will fail")
endif()

# glslc's flags: Vulkan 1.3 semantics and SPIR-V 1.3 modules, whose version word (the second 32-bit word) is
# 0x00010300. glslc's default module version for vulkan1.3 is SPIR-V 1.6, which writes a workgroup size set by
# specialisation constants (local_size_x_id) as LocalSizeId, an execution mode that needs the maintenance4 feature;
# SPIR-V 1.3 writes it as the WorkgroupSize built-in instead. The same flags as the Cross-Platform-AI tutorial's.
set(BK_SHADER_TARGET_ENV "vulkan1.3")
set(BK_SHADER_FLAGS "--target-env=${BK_SHADER_TARGET_ENV}" "--target-spv=spv1.3")
set(BK_SHADER_SPIRV_VERSION_WORD "0x00010300")

# bk_add_shader_target(<target> SOURCE_DIR <dir> OUTPUT_DIR <dir> NAMES_VAR <variable>)
#
# Compiles every <name>.comp directly in SOURCE_DIR to OUTPUT_DIR/<name>.spv with glslc and BK_SHADER_FLAGS, in
# <target>, a custom target of the default build, and sets <variable> to the list of the <name>s.
#
# Incremental: one command per shader, with glslc's dependency file, so a build recompiles exactly the shaders whose
# .comp or included files changed (or whose command line did). SOURCE_DIR is searched again at every build
# (CONFIGURE_DEPENDS), so adding a shader needs no CMake change.
#
# SOURCE_DIR holds the human-written shaders (CONTEXT §3). A file there that looks like shader code but would not be
# compiled would leave its pipeline missing without a word, so it stops the configure step, also when it is added
# after the first configure: a .comp in a subdirectory; a source of another shader stage or language (.vert, .frag,
# .geom, .tesc, .tese, .mesh, .task, the ray-tracing stages, .hlsl, .slang), or a SPIR-V file (.spv, .spvasm: the
# runner loads only the modules this rule writes); and an include file (.glsl) that defines main(), which reads as a
# compute shader under the wrong extension. Include files are not compiled on their own and may be anywhere under
# SOURCE_DIR; .glsl is their extension. Other files (.gitkeep, a README) are left alone.
function(bk_add_shader_target target)
  cmake_parse_arguments(PARSE_ARGV 1 _arg "" "SOURCE_DIR;OUTPUT_DIR;NAMES_VAR" "")
  file(RELATIVE_PATH _shown_dir "${PROJECT_SOURCE_DIR}" "${_arg_SOURCE_DIR}")

  file(GLOB_RECURSE _files CONFIGURE_DEPENDS LIST_DIRECTORIES false
    RELATIVE "${_arg_SOURCE_DIR}"
    "${_arg_SOURCE_DIR}/*")
  set(_names "")
  set(_refused "")
  foreach(_file IN LISTS _files)
    get_filename_component(_extension "${_file}" LAST_EXT)
    string(TOLOWER "${_extension}" _extension)
    if(_file MATCHES "^([^/]+)\\.comp$")
      list(APPEND _names "${CMAKE_MATCH_1}")
    elseif(_extension MATCHES
           "^\\.(comp|vert|frag|geom|tesc|tese|mesh|task|rgen|rint|rahit|rchit|rmiss|rcall|hlsl|slang|spv|spvasm)$")
      list(APPEND _refused "${_shown_dir}/${_file}")
    elseif(_extension STREQUAL ".glsl")
      file(STRINGS "${_arg_SOURCE_DIR}/${_file}" _main_lines REGEX "void[ \t]+main[ \t]*\\(")
      if(_main_lines)
        list(APPEND _refused "${_shown_dir}/${_file} (an include file, but it defines main())")
      endif()
    endif()
  endforeach()
  if(_refused)
    list(JOIN _refused "\n  " _refused_text)
    message(FATAL_ERROR
      "The Vulkan shader rule would not compile these files, so their pipelines would be missing from bk_vk:\n"
      "  ${_refused_text}\n"
      "It compiles every <name>.comp directly in ${_shown_dir}/ to <name>.spv (CONTEXT §3: one file per variant, "
      "named op<nn>_<name>_<variant>), and nothing else: the runner loads only those modules. Rename or move them. "
      "Include files are not compiled on their own and may be anywhere under ${_shown_dir}/: name them .glsl, "
      "without a main().")
  endif()

  set(_depfile_dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/${target}.dir")
  file(MAKE_DIRECTORY "${_arg_OUTPUT_DIR}" "${_depfile_dir}")
  set(_outputs "")
  foreach(_name IN LISTS _names)
    set(_source "${_arg_SOURCE_DIR}/${_name}.comp")
    set(_output "${_arg_OUTPUT_DIR}/${_name}.spv")
    set(_depfile "${_depfile_dir}/${_name}.d")
    add_custom_command(
      OUTPUT "${_output}"
      COMMAND Vulkan::glslc ${BK_SHADER_FLAGS} -MD -MF "${_depfile}" -o "${_output}" "${_source}"
      DEPENDS "${_source}"
      DEPFILE "${_depfile}"
      COMMENT "Compiling shader ${_shown_dir}/${_name}.comp"
      VERBATIM)
    list(APPEND _outputs "${_output}")
  endforeach()
  add_custom_target(${target} ALL DEPENDS ${_outputs})
  set(${_arg_NAMES_VAR} "${_names}" PARENT_SCOPE)
endfunction()
