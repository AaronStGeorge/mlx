#pragma once

#include <span>
#include <string_view>

#include "mlx/backend/hrx/runtime.h"

namespace mlx::core::hrx {

using Executable = ::hrx::runtime::hrx_ptr<
    hrx_executable_t,
    hrx_executable_retain,
    hrx_executable_release>;

Executable compile_loom(
    hrx_device_t device,
    std::string_view target,
    std::string_view source,
    std::string_view root,
    std::span<const LoomConfig> config);

} // namespace mlx::core::hrx
