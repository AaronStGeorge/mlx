find_package(hrx CONFIG REQUIRED)

add_subdirectory(kernels)

target_sources(
  mlx
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/device_info.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/eval.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/llama_ops.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/qwen_router.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/qwen_quant.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache_update.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/host_ops.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/matmul.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/primitives.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/runtime.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/allocator.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/event.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/../no_gpu/fence.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/unsupported.cpp)
target_link_libraries(mlx PRIVATE hrx::hrx)
