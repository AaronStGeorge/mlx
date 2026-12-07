#include <algorithm>
#include <limits>
#include <utility>

#include "mlx/backend/common/copy.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/tensor_layout.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t block_width = 256;

bool fits_cache_kernel(const array& x) {
  return std::in_range<uint32_t>(x.size()) &&
      std::all_of(x.strides().begin() + 1, x.strides().end(), [](auto stride) {
           return std::in_range<int32_t>(stride);
         });
}

void copy_tokens(Stream s, const array& src, array& dst, uint32_t first_token) {
  int64_t low = 0;
  for (int axis = 1; axis < 4; ++axis) {
    low += std::min<int64_t>(0, src.strides(axis)) * (src.shape(axis) - 1);
  }

  // Bind at the lowest address when a reversed view reads before its origin.
  const array* binding = &src;
  array base({}, src.dtype(), nullptr, {});
  if (low < 0) {
    if (!std::in_range<uint32_t>(-low)) {
      throw hrx::unsupported_tensor(
          "SliceUpdate", src, "source origin exceeds a 32-bit index");
    }
    base.copy_shared_buffer(src, {}, {true, true, true}, 1, low);
    binding = &base;
  }
  const uint32_t n = src.size();
  hrx::dispatch(
      s,
      "copy_cache_tokens",
      hrx::grid_stride_groups(n, block_width),
      block_width,
      {binding, &dst},
      {n,
       uint32_t(src.shape(2)),
       uint32_t(src.shape(3)),
       first_token,
       uint32_t(-low),
       uint32_t(src.strides(1)),
       uint32_t(src.strides(2)),
       uint32_t(src.strides(3)),
       uint32_t(dst.strides(1)),
       uint32_t(dst.strides(2)),
       uint32_t(dst.strides(3))});
}

bool is_token_cache(const array& in) {
  return in.ndim() == 4 && in.shape(0) == 1 && in.itemsize() == 2;
}

} // namespace

void SliceUpdate::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& cache = inputs[0];
  const auto& update = inputs[1];
  if (!update.size()) {
    out.copy_shared_buffer(cache);
    return;
  }
  if (reduce_type_ != None || !is_token_cache(cache) ||
      cache.shape(1) != update.shape(1) || cache.shape(3) != update.shape(3) ||
      std::any_of(
          strides_.begin(),
          strides_.end(),
          [](int step) { return step != 1; }) ||
      !fits_cache_kernel(cache) || !fits_cache_kernel(update)) {
    throw hrx::unsupported_tensor(
        "SliceUpdate",
        cache,
        "requires unit-step token-axis replacement of a 16-bit [1, H, T, D] cache");
  }

  // A broadcast or overlapping view needs writable storage for every index.
  const auto copy_type =
      cache.flags().row_contiguous ? CopyType::Vector : CopyType::General;
  if (!set_copy_output_data(cache, out, copy_type)) {
    copy_tokens(stream(), cache, out, 0);
  }
  copy_tokens(stream(), update, out, start_indices_[2]);
}

void Concatenate::eval_gpu(const std::vector<array>& inputs, array& out) {
  out.set_data(allocator::malloc(out.nbytes()));
  if (!out.size()) {
    return;
  }

  // Prefix views of the KV cache have gaps between heads on both sides of
  // growth.
  if (axis_ == 2 && is_token_cache(out) && fits_cache_kernel(out) &&
      std::all_of(inputs.begin(), inputs.end(), fits_cache_kernel)) {
    uint32_t first_token = 0;
    for (const auto& in : inputs) {
      if (in.size()) {
        copy_tokens(stream(), in, out, first_token);
        first_token += in.shape(2);
      }
    }
    return;
  }
  if ((out.itemsize() != 2 && out.itemsize() != 4) ||
      !std::in_range<uint32_t>(out.size())) {
    throw hrx::unsupported_tensor(
        "Concatenate",
        out,
        "requires 16- or 32-bit elements and a 32-bit output index");
  }
  uint32_t inner = 1;
  for (int i = axis_ + 1; i < out.ndim(); ++i) {
    inner *= out.shape(i);
  }
  const uint32_t output_span = inner * out.shape(axis_);
  uint32_t offset = 0;
  for (const auto& in : inputs) {
    if (!in.size()) {
      continue;
    }
    const auto dense = hrx::row_contiguous(in, stream());
    const uint32_t count = in.size();
    const uint32_t input_span = inner * in.shape(axis_);
    hrx::dispatch(
        stream(),
        out.itemsize() == 2 ? "concat_16" : "concat_32",
        hrx::grid_stride_groups(count, block_width),
        block_width,
        {&dense, &out},
        {count, input_span, output_span, offset});
    offset += input_span;
  }
}

} // namespace mlx::core
