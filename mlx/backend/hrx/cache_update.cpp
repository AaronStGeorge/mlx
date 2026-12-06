#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

#include "mlx/backend/common/copy.h"
#include "mlx/backend/hrx/host_ops.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t block_width = 256;

bool fits_cache_kernel(const array& x) {
  constexpr auto max_grid =
      std::numeric_limits<uint32_t>::max() / block_width * block_width;
  return x.size() <= max_grid &&
      std::in_range<uint32_t>(x.offset() / x.itemsize()) &&
      std::all_of(x.strides().begin() + 1, x.strides().end(), [](auto stride) {
        return std::in_range<int32_t>(stride);
      });
}

void copy_tokens(Stream s, const array& src, array& dst, uint32_t first_token) {
  const array* binding = &src;
  uint32_t origin = 0;
  std::optional<array> backing;
  if (std::any_of(src.strides().begin() + 1, src.strides().end(),
                  [](auto stride) { return stride < 0; })) {
    // An HRX binding starts at its view offset. Reversed views also read
    // before that offset, so bind the allocation and pass the logical origin.
    origin = src.offset() / src.itemsize();
    backing.emplace(Shape{}, src.dtype(), nullptr, std::vector<array>{});
    backing->copy_shared_buffer(src, {}, {true, true, true}, 1, -int64_t(origin));
    binding = &*backing;
  }

  const uint32_t n = src.size();
  hrx::dispatch(
      s, "cache_update_bf16", 1 + (n - 1) / block_width, block_width,
      {binding, &dst},
      {n, uint32_t(src.shape(2)), uint32_t(src.shape(3)), first_token, origin,
       uint32_t(src.strides(1)), uint32_t(src.strides(2)), uint32_t(src.strides(3)),
       uint32_t(dst.strides(1)), uint32_t(dst.strides(2)), uint32_t(dst.strides(3))});
}

} // namespace

void SliceUpdate::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& cache = inputs[0];
  const auto& update = inputs[1];
  if (!update.size()) {
    out.copy_shared_buffer(cache);
    return;
  }

  if (reduce_type_ != None || cache.dtype() != bfloat16 || cache.ndim() != 4 ||
      cache.shape(0) != 1 || cache.shape(1) != update.shape(1) ||
      cache.shape(3) != update.shape(3) ||
      std::any_of(strides_.begin(), strides_.end(), [](int step) { return step != 1; }) ||
      !fits_cache_kernel(cache) || !fits_cache_kernel(update)) {
    return hrx::eval_on_cpu<SliceUpdate>(
        stream(), inputs, out, reduce_type_, start_indices_, end_indices_, strides_);
  }

  // Dense, unaliased caches can donate their storage. A broadcast or
  // overlapping view needs an independently writable entry for every index.
  const auto copy_type = cache.flags().contiguous && cache.data_size() == cache.size()
      ? CopyType::Vector
      : CopyType::General;
  if (!set_copy_output_data(cache, out, copy_type)) {
    copy_tokens(stream(), cache, out, 0);
  }
  copy_tokens(stream(), update, out, start_indices_[2]);
}

} // namespace mlx::core
