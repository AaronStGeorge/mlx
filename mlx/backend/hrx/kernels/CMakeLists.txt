file(GLOB sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.loom")
set(header "${CMAKE_CURRENT_BINARY_DIR}/hrx_kernels.h")
add_custom_command(
  OUTPUT "${header}"
  COMMAND ${CMAKE_COMMAND} "-DSOURCES=${sources}" "-DOUTPUT=${header}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
  DEPENDS ${sources} embed.cmake
  VERBATIM)
add_custom_target(mlx_hrx_kernel_sources DEPENDS "${header}")
add_dependencies(mlx mlx_hrx_kernel_sources)
target_include_directories(mlx PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE-OCML.txt")
  include(GNUInstallDirs)
  install(FILES LICENSE-OCML.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/mlx)
endif()
