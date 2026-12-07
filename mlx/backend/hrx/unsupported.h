#pragma once

#include <stdexcept>

#include <fmt/ranges.h>

#include "mlx/array.h"
#include "mlx/dtype_utils.h"

namespace mlx::core::hrx {

[[noreturn]] inline void
unsupported(const char* name, Dtype dtype, const Shape& shape) {
  throw std::runtime_error(
      fmt::format(
          "[HRX] Unsupported {} for dtype {} and shape [{}].",
          name,
          dtype_to_string(dtype),
          fmt::join(shape, ", ")));
}

} // namespace mlx::core::hrx
