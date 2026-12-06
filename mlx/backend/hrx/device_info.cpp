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
  using Info = std::unordered_map<std::string, std::variant<std::string, size_t>>;
  static const Info info{
      {"device_name", std::string("AMD Strix Halo (HRX)")},
      {"architecture", std::string("gfx1151")}};
  static const Info empty;
  return device_index == 0 && is_available() ? info : empty;
}

} // namespace mlx::core::gpu
