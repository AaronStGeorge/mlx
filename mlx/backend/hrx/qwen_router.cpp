#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <string>

#include "mlx/backend/common/utils.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/tensor_layout.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t block_width = 256;
constexpr uint32_t wave_width = 32;
constexpr uint32_t max_grid = UINT32_MAX / block_width * block_width;

bool router_dtype(Dtype dtype) {
  return dtype == bfloat16 || dtype == float16 || dtype == float32;
}

std::string kernel_name(const char* operation, Dtype dtype) {
  const char* suffix = dtype == bfloat16 ? "_bf16"
      : dtype == float16                 ? "_f16"
                                         : "_f32";
  return std::string(operation) + suffix;
}

uint32_t blocks(size_t count) {
  return hrx::grid_stride_groups(count, block_width);
}

void dispatch_rows(
    Stream stream,
    const std::string& name,
    const array& x,
    array& out,
    size_t rows,
    uint32_t columns,
    uint32_t width) {
  // Each workgroup owns one row. Rebase each batch at its first row so the
  // physical grid fits the Loom X dimension.
  const size_t max_rows = INT32_MAX / width;
  for (size_t first = 0; first < rows; first += max_rows) {
    const size_t batch = std::min(rows - first, max_rows);
    const size_t offset = first * columns;
    hrx::dispatch(
        stream,
        name.c_str(),
        batch,
        width,
        {&x, &out},
        {columns},
        {offset, offset});
  }
}

bool set_empty_output(array& out) {
  if (out.size()) {
    return false;
  }
  out.set_data(allocator::malloc(0));
  return true;
}

// A token's slice of the partitioned expert indices can have padding between
// rows. Broadcast weights have a zero stride along the hidden dimension.
struct RowStrides {
  uint32_t row;
  uint32_t column;
};

std::optional<RowStrides> row_strides(const array& x) {
  if (!x.ndim() || x.flags().row_contiguous) {
    return RowStrides{uint32_t(x.ndim() ? x.shape(-1) : 1), 1};
  }
  auto shape = x.shape();
  auto strides = x.strides();
  auto column = shape.back() == 1 ? 0 : strides.back();
  shape.pop_back();
  strides.pop_back();
  auto [outer, steps] = collapse_contiguous_dims(shape, strides);
  auto row = outer.empty() || outer[0] == 1 ? 0 : steps[0];
  if (outer.size() > 1 || row < 0 || row > UINT32_MAX || column < 0 ||
      column > UINT32_MAX) {
    return std::nullopt;
  }
  return RowStrides{uint32_t(row), uint32_t(column)};
}

} // namespace

void Softmax::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (set_empty_output(out)) {
    return;
  }
  const auto& x = inputs[0];
  const uint32_t columns = x.shape(-1);
  const size_t rows = out.size() / columns;
  if (!router_dtype(x.dtype()) || !x.flags().row_contiguous ||
      (!precise_ && x.dtype() != float32) || rows > UINT32_MAX / wave_width) {
    throw hrx::unsupported_tensor(
        "Softmax",
        x,
        "requires row-contiguous float32 or precise narrow-float input and a 32-bit grid");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_softmax", x.dtype());
  dispatch_rows(stream(), name, x, out, rows, columns, wave_width);
}

void ArgPartition::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (set_empty_output(out)) {
    return;
  }
  const auto& x = inputs[0];
  const uint32_t columns = x.shape(axis_);
  if (!router_dtype(x.dtype()) || axis_ != int(x.ndim()) - 1 ||
      !x.flags().row_contiguous || columns > block_width) {
    throw hrx::unsupported_tensor(
        "ArgPartition",
        x,
        "requires the last axis of a dense float tensor with at most 256 columns");
  }
  const uint32_t width = std::bit_ceil(columns);
  const size_t rows = x.size() / columns;
  if (rows > UINT32_MAX / width) {
    throw hrx::unsupported_tensor("ArgPartition", x, "requires a 32-bit grid");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_argpartition", x.dtype());
  dispatch_rows(stream(), name, x, out, rows, columns, width);
}

void ArgSort::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (set_empty_output(out)) {
    return;
  }
  const auto& x = inputs[0];
  int format;
  switch (x.dtype()) {
    case float32:
      format = 0;
      break;
    case float16:
      format = 1;
      break;
    case bfloat16:
      format = 2;
      break;
    case uint32:
      format = 3;
      break;
    case int32:
      format = 4;
      break;
    default:
      throw hrx::unsupported_tensor(
          "ArgSort", x, "supports float32, float16, bfloat16, uint32 and int32");
  }

  const uint32_t columns = x.shape(axis_);
  const uint32_t tiles = (columns - 1) / block_width + 1;
  const uint32_t width = std::bit_ceil(std::min(columns, block_width));
  const size_t groups = x.size() / columns * tiles;
  if (groups > INT32_MAX / width) {
    throw hrx::unsupported_tensor("ArgSort", x, "requires a 32-bit tile grid");
  }
  uint32_t inner = 1;
  for (int i = axis_ + 1; i < int(x.ndim()); ++i) {
    inner *= x.shape(i);
  }
  const array dense = hrx::row_contiguous(x, stream());
  out.set_data(allocator::malloc(out.nbytes()));
  array scratch(out.shape(), uint32, nullptr, {});
  array* sorted = &out;
  array* next = &scratch;
  if (tiles > 1) {
    scratch.set_data(allocator::malloc(out.nbytes()));
    // Choose the first destination so the last merge writes directly to out.
    if (std::bit_width(tiles - 1) % 2) {
      std::swap(sorted, next);
    }
  }
  hrx::dispatch(
      stream(),
      "argsort_tiles",
      groups,
      width,
      {&dense, sorted},
      {columns, inner, tiles},
      {},
      {{"sort_format", format}});
  for (uint32_t span = block_width; span < columns; span *= 2) {
    hrx::dispatch(
        stream(),
        "argsort_merge",
        blocks(out.size()),
        block_width,
        {&dense, sorted, next},
        {uint32_t(out.size()), columns, inner, span},
        {},
        {{"sort_format", format}});
    std::swap(sorted, next);
  }
}

void GatherAxis::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& x = inputs[0];
  const auto& indices = inputs[1];
  if (set_empty_output(out)) {
    return;
  }
  if (!x.size()) {
    throw hrx::unsupported_tensor("GatherAxis", x, "requires a nonempty axis");
  }
  auto steps = row_strides(indices);
  if (!router_dtype(x.dtype()) || indices.dtype() != uint32 ||
      axis_ != int(x.ndim()) - 1 || !x.flags().row_contiguous || !steps ||
      out.size() > max_grid) {
    throw hrx::unsupported_tensor(
        "GatherAxis",
        x,
        "requires the last axis of a dense float tensor, uint32 indices with uniform row/column strides, and a 32-bit grid");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_gather", x.dtype());
  hrx::dispatch(
      stream(),
      name.c_str(),
      blocks(out.size()),
      block_width,
      {&x, &indices, &out},
      {uint32_t(out.size()),
       uint32_t(x.shape(-1)),
       uint32_t(out.shape(-1)),
       steps->row,
       steps->column});
}

void Reduce::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (set_empty_output(out)) {
    return;
  }
  const auto& x = inputs[0];
  if (!router_dtype(x.dtype()) || reduce_type_ != Sum || axes_.size() != 1 ||
      !x.flags().row_contiguous || !x.size() || out.size() > max_grid) {
    throw hrx::unsupported_tensor(
        "Reduce",
        x,
        "requires single-axis sums of a nonempty dense float tensor and a 32-bit grid");
  }
  const int axis = axes_.front();
  uint32_t inner = 1;
  for (int i = axis + 1; i < int(x.ndim()); ++i) {
    inner *= x.shape(i);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_sum", x.dtype());
  hrx::dispatch(
      stream(),
      name.c_str(),
      blocks(out.size()),
      block_width,
      {&x, &out},
      {uint32_t(out.size()), uint32_t(x.shape(axis)), inner});
}

} // namespace mlx::core
