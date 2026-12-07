// Greedy sampling operates on the last dimension of the logits.

#include "mlx/backend/hrx/elementwise.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/unsupported.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t width = 256;
constexpr uint32_t tile = 4 * width;

int sampling_format(const Primitive& op, const array& in) {
  switch (in.dtype()) {
    case float32:
      return 0;
    case float16:
      return 1;
    case bfloat16:
      return 2;
    default:
      hrx::unsupported(op.name(), in.dtype(), in.shape());
  }
}

array row_contiguous(const array& in, Stream stream) {
  if (in.flags().row_contiguous) {
    return in;
  }
  array packed(in.shape(), in.dtype(), nullptr, {});
  hrx::copy_contiguous(in, packed, stream);
  return packed;
}

uint32_t sampling_tiles(const Primitive& op, const array& in) {
  const uint32_t tiles = 1 + (in.shape(-1) - 1) / tile;
  // The final workgroup processes one tile result per lane.
  if (tiles > width) {
    hrx::unsupported(op.name(), in.dtype(), in.shape());
  }
  return tiles;
}

void logsumexp_bf16(Stream stream, const array& row, array& out, uint32_t tiles) {
  const uint32_t count = row.shape(-1);
  // Keep the original global maximum, exponential, and fixed sum tree. A
  // per-tile normalization changes the rounded BF16 log probabilities.
  hrx::dispatch_reduction(
      stream,
      row,
      out,
      {{int(tiles), float32}, {int(tiles + 1), float32}},
      {{"lse_max_bf16", tiles, width, {0, 2}, {count}},
       {"lse_sum_bf16", tiles, width, {0, 2, 3}, {count}},
       {"lse_finish_tree", 1, width, {3, 1}, {tiles}}});
}

} // namespace

void ArgReduce::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& in = inputs[0];
  if (reduce_type_ != ArgMax || axis_ != in.ndim() - 1 || out.size() != 1) {
    hrx::unsupported(name(), in.dtype(), in.shape());
  }
  const auto format = sampling_format(*this, in);
  const auto tiles = sampling_tiles(*this, in);
  auto row = row_contiguous(in, stream());
  array keys(allocator::malloc(tiles * sizeof(uint32_t)), {int(tiles)}, uint32);
  array indices(
      allocator::malloc(tiles * sizeof(uint32_t)), {int(tiles)}, uint32);
  out.set_data(allocator::malloc(out.nbytes()));
  hrx::dispatch(
      stream(),
      "argmax_tiles",
      tiles,
      width,
      {&row, &keys, &indices},
      {uint32_t(in.shape(-1))},
      {},
      {{"sampling.format", format}});
  hrx::dispatch(
      stream(), "argmax_finish", 1, width, {&keys, &indices, &out}, {tiles});
}

void LogSumExp::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& in = inputs[0];
  if (out.size() != 1) {
    hrx::unsupported(name(), in.dtype(), in.shape());
  }
  const auto format = sampling_format(*this, in);
  const auto tiles = sampling_tiles(*this, in);
  auto row = row_contiguous(in, stream());
  out.set_data(allocator::malloc(out.nbytes()));
  if (in.dtype() == bfloat16) {
    logsumexp_bf16(stream(), row, out, tiles);
    return;
  }
  hrx::dispatch_reduction(
      stream(),
      row,
      out,
      {{int(tiles), float32}, {int(tiles), float32}},
      {
          {"logsumexp_tiles",
           tiles,
           width,
           {0, 2, 3},
           {uint32_t(in.shape(-1))},
           {{"sampling.format", format}}},
          {"logsumexp_finish",
           1,
           width,
           {2, 3, 1},
           {tiles},
           {{"sampling.format", format}}},
      });
}

} // namespace mlx::core
