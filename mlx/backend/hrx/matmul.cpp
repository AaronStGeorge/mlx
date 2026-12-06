#include <algorithm>
#include <limits>

#include "mlx/backend/hrx/runtime.h"
#include "mlx/primitives.h"

namespace mlx::core {

void Matmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& x = inputs[0];
  const auto& weights = inputs[1];
  if (out.dtype() != float32 || x.ndim() != 2 || x.shape(0) != 1 ||
      weights.ndim() != 2) {
    throw std::invalid_argument("[matmul] HRX supports float32 [1,K] @ [K,N].");
  }
  if (weights.size() &&
      (!x.flags().row_contiguous || !weights.flags().col_contiguous)) {
    throw std::invalid_argument(
        "[matmul] HRX requires a contiguous vector and column-contiguous weights.");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  if (!out.size()) {
    return;
  }
  const auto columns = static_cast<uint32_t>(x.shape(1));
  const auto rows = static_cast<uint32_t>(weights.shape(1));
  // Empty inputs have no HRX buffer. The kernel skips both reads for K = 0.
  const auto* x_buffer = columns ? &x : &out;
  const auto* weight_buffer = columns ? &weights : &out;
  constexpr uint32_t width = 128;
  constexpr uint32_t rows_per_group = 4;
  // The AQL grid extent in workitems must fit in a 32-bit word.
  constexpr auto max_rows =
      (std::numeric_limits<uint32_t>::max() / width) * rows_per_group;
  for (uint32_t first = 0; first < rows;) {
    const uint32_t count = std::min(rows - first, max_rows);
    hrx::dispatch(
        stream(),
        "matvec_f32",
        (count + rows_per_group - 1) / rows_per_group,
        width,
        {x_buffer, weight_buffer, &out},
        {columns, rows, first});
    first += count;
  }
}

} // namespace mlx::core
