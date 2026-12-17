# A check of one compiled shader, run by ctest as
#   cmake -D SPIRV_VAL=<path of spirv-val, or ...-NOTFOUND> -D TARGET_ENV=<glslc's --target-env> -D MODULE=<path>
#         -P spirv_val.cmake
# spirv-val, from the same directory as glslc (cmake/BkShaders.cmake), must accept the module for the target
# environment the shader rule compiles for.

if(NOT SPIRV_VAL)
  message(FATAL_ERROR
    "spirv-val was not found next to glslc (cmake/BkShaders.cmake looks only there, so that it comes from the same "
    "Vulkan SDK), so ${MODULE} cannot be validated. The Vulkan SDK's bin/ has it; configure again once it is there.")
endif()
if(NOT EXISTS "${MODULE}")
  message(FATAL_ERROR "${MODULE} does not exist: build the shaders first (cmake --build --preset vulkan)")
endif()

execute_process(COMMAND "${SPIRV_VAL}" --target-env "${TARGET_ENV}" "${MODULE}"
                RESULT_VARIABLE _code OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
if(NOT _code EQUAL 0)
  message(FATAL_ERROR "spirv-val --target-env ${TARGET_ENV} ${MODULE}: exit ${_code}\n${_output}")
endif()
message(STATUS "spirv-val --target-env ${TARGET_ENV}: ${MODULE} is valid")
