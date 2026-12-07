#include <algorithm>
#include <cstdint>
#include <limits>

#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/tensor_layout.h"
#include "mlx/primitives.h"

namespace mlx::core {

namespace {

constexpr uint32_t block_width = 256;
constexpr uint32_t max_grid = std::numeric_limits<uint32_t>::max();

uint32_t blocks(size_t count) {
  return hrx::grid_stride_groups(uint32_t(count), block_width);
}

} // namespace

void Full::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& value = inputs[0];
  if (!out.size()) {
    out.set_data(allocator::malloc(0));
    return;
  }
  if (value.flags().row_contiguous) {
    out.copy_shared_buffer(value);
    return;
  }
  if (value.data_size() != 1) {
    hrx::copy_contiguous(value, out, stream());
    return;
  }
  if (out.size() > max_grid) {
    throw hrx::unsupported_tensor(
        "Full", out, "scalar fill exceeds a 32-bit index");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  hrx::dispatch(
      stream(),
      "fill_scalar",
      blocks(out.size()),
      block_width,
      {&value, &out},
      {uint32_t(out.size()), uint32_t(out.itemsize())});
}

void Gather::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& table = inputs[0];
  if (!out.size()) {
    out.set_data(allocator::malloc(0));
    return;
  }
  if (axes_.size() != 1 || axes_[0] != 0 || slice_sizes_[0] != 1 ||
      !std::equal(
          slice_sizes_.begin() + 1,
          slice_sizes_.end(),
          table.shape().begin() + 1) ||
      (inputs[1].dtype() != int32 && inputs[1].dtype() != uint32) ||
      (out.itemsize() != 2 && out.itemsize() != 4) || out.size() > max_grid) {
    throw hrx::unsupported_tensor(
        "Gather",
        table,
        "requires 16- or 32-bit rows on axis zero, 32-bit indices, and a 32-bit output index");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto indices = hrx::row_contiguous(inputs[1], stream());
  const auto rows = table.size() ? hrx::row_contiguous(table, stream()) : out;
  const auto cols = uint32_t(out.size() / indices.size());
  const char* kernel =
      out.itemsize() == 2 ? "gather_rows_16" : "gather_rows_32";
  hrx::dispatch(
      stream(),
      kernel,
      blocks(out.size()),
      block_width,
      {&rows, &indices, &out},
      {uint32_t(out.size()),
       uint32_t(table.shape(0)),
       cols,
       uint32_t(indices.dtype() == int32)});
}

} // namespace mlx::core
