#pragma once

#include <sstream>
#include <stdexcept>

#include "mlx/backend/hrx/elementwise.h"
#include "mlx/utils.h"

namespace mlx::core::hrx {

inline array row_contiguous(const array& in, Stream stream) {
  if (!in.size() || in.flags().row_contiguous) {
    return in;
  }
  array dense(in.shape(), in.dtype(), nullptr, {});
  copy_contiguous(in, dense, stream);
  return dense;
}

inline std::invalid_argument
unsupported_tensor(const char* primitive, const array& a, const char* reason) {
  std::ostringstream message;
  message << '[' << primitive << "] HRX " << reason << " (dtype " << a.dtype()
          << ", shape " << a.shape() << ").";
  return std::invalid_argument(message.str());
}

} // namespace mlx::core::hrx
