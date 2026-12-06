find_program(MLX_HRX_LOOM_COMPILE NAMES loom-compile REQUIRED)
find_program(MLX_HRX_HIP_CLANG NAMES amdclang++ clang++
             HINTS "$ENV{ROCM_PATH}/llvm/bin" /opt/rocm/llvm/bin REQUIRED)

set(add_hsaco ${CMAKE_CURRENT_BINARY_DIR}/add_gfx1151.hsaco)
add_custom_command(
  OUTPUT ${add_hsaco}
  COMMAND ${MLX_HRX_LOOM_COMPILE} ${CMAKE_CURRENT_SOURCE_DIR}/add.loom
          --target=amdgpu:gfx1151 --format=amdgpu-hsaco --output=${add_hsaco}
  DEPENDS add.loom ${MLX_HRX_LOOM_COMPILE}
  VERBATIM)

set(model_hsaco ${CMAKE_CURRENT_BINARY_DIR}/model_gfx1151.hsaco)
set(model_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/concat.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/llama_ops.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/matvec.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/cache_update.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/qwen_router.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/qwen_quant.hip)
add_custom_command(
  OUTPUT ${model_hsaco}
  COMMAND ${MLX_HRX_HIP_CLANG} --offload-arch=gfx1151 --offload-device-only
          --no-gpu-bundle-output -mcode-object-version=5 -fgpu-rdc -nogpuinc
          -O3 ${model_sources} -o ${model_hsaco}
  DEPENDS ${model_sources} ${MLX_HRX_HIP_CLANG}
  VERBATIM)

foreach(name IN ITEMS add_gfx1151 model_gfx1151)
  set(hsaco ${CMAKE_CURRENT_BINARY_DIR}/${name}.hsaco)
  set(header ${CMAKE_CURRENT_BINARY_DIR}/${name}.h)
  add_custom_command(
    OUTPUT ${header}
    COMMAND ${CMAKE_COMMAND} -DINPUT=${hsaco} -DOUTPUT=${header} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake
    DEPENDS ${hsaco} embed.cmake
    VERBATIM)
  list(APPEND headers ${header})
endforeach()

add_custom_target(mlx_hrx_kernel DEPENDS ${headers})
add_dependencies(mlx mlx_hrx_kernel)
target_include_directories(mlx PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
