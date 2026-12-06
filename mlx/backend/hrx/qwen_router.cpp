#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "mlx/backend/common/utils.h"
#include "mlx/backend/hrx/host_ops.h"
#include "mlx/backend/hrx/runtime.h"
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
  const char* suffix =
      dtype == bfloat16 ? "_bf16" : dtype == float16 ? "_f16" : "_f32";
  return std::string(operation) + suffix;
}

uint32_t blocks(size_t count) {
  return (count + block_width - 1) / block_width;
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

template <typename Op>
void router_binary(
    Stream s,
    const std::vector<array>& inputs,
    array& out) {
  const auto& a = inputs[0];
  const auto& b = inputs[1];
  if (set_empty_output(out)) {
    return;
  }
  auto left = row_strides(a);
  auto right = row_strides(b);
  if (!router_dtype(out.dtype()) || out.size() > max_grid || !left || !right) {
    return hrx::eval_on_cpu<Op>(s, inputs, out);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const uint32_t count = out.size();
  constexpr bool multiply = std::is_same_v<Op, Multiply>;
  if (multiply && out.dtype() == float32 && a.flags().row_contiguous &&
      b.flags().row_contiguous) {
    return hrx::dispatch(
        s, "multiply_f32", blocks(count), block_width, {&a, &b, &out}, {count});
  }
  const auto name = kernel_name(
      multiply ? "router_multiply" : "router_divide", out.dtype());
  const uint32_t columns = out.ndim() ? out.shape(-1) : 1;
  hrx::dispatch(
      s, name.c_str(), blocks(count), block_width, {&a, &b, &out},
      {count, columns, left->row, left->column, right->row, right->column});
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
    return hrx::eval_on_cpu<Softmax>(stream(), inputs, out, precise_);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_softmax", x.dtype());
  hrx::dispatch(
      stream(), name.c_str(), rows, wave_width, {&x, &out}, {columns});
}

void ArgPartition::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (set_empty_output(out)) {
    return;
  }
  const auto& x = inputs[0];
  const uint32_t columns = x.shape(axis_);
  if (!router_dtype(x.dtype()) || axis_ != int(x.ndim()) - 1 ||
      !x.flags().row_contiguous || columns > block_width) {
    return hrx::eval_on_cpu<ArgPartition>(stream(), inputs, out, kth_, axis_);
  }
  const uint32_t width = std::bit_ceil(columns);
  const size_t rows = x.size() / columns;
  if (rows > UINT32_MAX / width) {
    return hrx::eval_on_cpu<ArgPartition>(stream(), inputs, out, kth_, axis_);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_argpartition", x.dtype());
  hrx::dispatch(stream(), name.c_str(), rows, width, {&x, &out}, {columns});
}

void GatherAxis::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& x = inputs[0];
  const auto& indices = inputs[1];
  if (set_empty_output(out)) {
    return;
  }
  if (!x.size()) {
    throw std::invalid_argument("[take_along_axis] Cannot take from an empty axis.");
  }
  auto steps = row_strides(indices);
  if (!router_dtype(x.dtype()) || indices.dtype() != uint32 ||
      axis_ != int(x.ndim()) - 1 || !x.flags().row_contiguous || !steps ||
      out.size() > max_grid) {
    return hrx::eval_on_cpu<GatherAxis>(stream(), inputs, out, axis_);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_gather", x.dtype());
  hrx::dispatch(
      stream(), name.c_str(), blocks(out.size()), block_width,
      {&x, &indices, &out},
      {uint32_t(out.size()), uint32_t(x.shape(-1)), uint32_t(out.shape(-1)),
       steps->row, steps->column});
}

void Reduce::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (set_empty_output(out)) {
    return;
  }
  const auto& x = inputs[0];
  if (!router_dtype(x.dtype()) || reduce_type_ != Sum || axes_.size() != 1 ||
      !x.flags().row_contiguous || !x.size() || out.size() > max_grid) {
    return hrx::eval_on_cpu<Reduce>(stream(), inputs, out, reduce_type_, axes_);
  }
  const int axis = axes_.front();
  uint32_t inner = 1;
  for (int i = axis + 1; i < int(x.ndim()); ++i) {
    inner *= x.shape(i);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  const auto name = kernel_name("router_sum", x.dtype());
  hrx::dispatch(
      stream(), name.c_str(), blocks(out.size()), block_width, {&x, &out},
      {uint32_t(out.size()), uint32_t(x.shape(axis)), inner});
}

void Divide::eval_gpu(const std::vector<array>& inputs, array& out) {
  router_binary<Divide>(stream(), inputs, out);
}

void Multiply::eval_gpu(const std::vector<array>& inputs, array& out) {
  router_binary<Multiply>(stream(), inputs, out);
}

} // namespace mlx::core
