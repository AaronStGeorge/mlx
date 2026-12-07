#include "mlx/backend/hrx/runtime.h"
#include "mlx/io/load.h"
#include "mlx/primitives.h"

namespace mlx::core {

void Load::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (swap_endianness_ && out.itemsize() > 1) {
    hrx::unsupported("byte-swapped Load", out);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  if (out.size()) {
    // Read into fresh coherent storage before scheduling the first consumer.
    reader_->read(out.data<char>(), out.nbytes(), offset_);
  }
}

} // namespace mlx::core
