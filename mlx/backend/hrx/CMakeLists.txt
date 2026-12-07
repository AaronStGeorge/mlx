find_package(hrx CONFIG REQUIRED)
find_program(MLX_HRX_LOOM_COMPILE NAMES loom-compile REQUIRED)

add_subdirectory(kernels)

target_sources(
  mlx
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/allocator.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache_update.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/compiled.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/device_info.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/eval.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/event.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/indexed_rows.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/llama_ops.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/load.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/loom_jit.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/matmul.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/primitives.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/quantized.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/qwen_router.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/runtime.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/sampling.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/unsupported.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/../no_gpu/fence.cpp)
target_link_libraries(mlx PRIVATE hrx::hrx)
set_target_properties(mlx PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
target_compile_definitions(mlx PRIVATE MLX_BUILD_HRX)
if(NOT MLX_BUILD_CPU)
  target_compile_definitions(mlx PRIVATE MLX_HRX_ONLY)
endif()

set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/loom_jit.cpp
  TARGET_DIRECTORY mlx
  PROPERTIES COMPILE_DEFINITIONS
             "MLX_HRX_LOOM_COMPILE=\"${MLX_HRX_LOOM_COMPILE}\"")
