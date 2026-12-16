# BkTTMetalium.cmake: TT-Metalium lookup for bk_tt.
#
# Placeholder: stage S6 adds the TT-Metalium lookup here. The top-level
# CMakeLists.txt includes this file only when BK_TT is ON.

message(FATAL_ERROR
  "BK_TT=ON: the TT-Metalium lookup (cmake/BkTTMetalium.cmake) is "
  "implemented in S6. Configure with BK_TT=OFF until then.")
