#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/hrx/runtime.h"

namespace mlx::core::gpu {

bool is_available() {
  return hrx::available();
}

int device_count() {
  return is_available() ? 1 : 0;
}

const std::unordered_map<std::string, std::variant<std::string, size_t>>&
device_info(int device_index) {
  static const std::unordered_map<std::string, std::variant<std::string, size_t>>
      empty;
  return device_index == 0 && is_available() ? hrx::device_info() : empty;
}

} // namespace mlx::core::gpu
