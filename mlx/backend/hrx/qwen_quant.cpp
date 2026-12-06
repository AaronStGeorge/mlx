#include <algorithm>
#include <limits>
#include <optional>

#include "mlx/backend/hrx/runtime.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

// The packed kernel uses direct offsets for dense matrices. Other views carry
// their matrix strides and batch axes, including broadcast index dimensions.
array describe_views(std::vector<array>& bindings) {
  std::vector<int64_t> words(bindings.size());
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto& a = bindings[i];
    const int rank = a.ndim();
    const int matrix_dims = i < 4 ? std::min(rank, 2) : 0;
    int64_t low = 0;
    for (int d = 0; d < rank; ++d) {
      low += std::min<int64_t>(0, a.strides(d)) * (a.shape(d) - 1);
    }
    const auto start = words.size();
    words[i] = start;
    words.insert(
        words.end(),
        {-low, matrix_dims == 2 ? a.strides(-2) : 0,
         matrix_dims ? a.strides(-1) : 0, 0});
    for (int d = rank - matrix_dims - 1; d >= 0; --d) {
      if (a.shape(d) > 1) {
        words.push_back(a.shape(d));
        words.push_back(a.strides(d));
        ++words[start + 3];
      }
    }
    if (low < 0) {
      // Start the HRX binding at the lowest address of a reversed view.
      array base({}, a.dtype(), nullptr, {});
      base.copy_shared_buffer(a, {}, {true, true, true}, 1, low);
      bindings[i] = std::move(base);
    }
  }
  return array(words.begin(), {static_cast<int>(words.size())}, int64);
}

void affine_qmm(
    Stream stream,
    const std::vector<array>& inputs,
    array& out,
    QuantizationMode mode,
    int bits,
    int group_size,
    bool transpose,
    bool gather) {
  if (mode != QuantizationMode::Affine || bits != 4 || group_size != 64) {
    throw std::invalid_argument(
        "[quantized_matmul] HRX supports group size 64 with affine 4-bit weights.");
  }
  if (out.dtype() != bfloat16 && out.dtype() != float16 &&
      out.dtype() != float32) {
    throw std::invalid_argument(
        "[quantized_matmul] HRX supports bfloat16, float16 and float32.");
  }
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  const auto& scales = inputs[2];
  if (scales.ndim() != w.ndim() || scales.shape(-2) != w.shape(-2)) {
    throw std::invalid_argument(
        "[quantized_matmul] Weight and scale matrices require matching batch and row dimensions.");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  if (!out.size()) {
    return;
  }

  const uint32_t rows = x.ndim() >= 2 ? x.shape(-2) : 1;
  const uint32_t columns = out.shape(-1);
  const uint32_t inner = x.size() && w.size() ? x.shape(-1) : 0;
  const uint32_t type =
      out.dtype() == bfloat16 ? 0 : (out.dtype() == float16 ? 1 : 2);
  std::vector<array> bindings(inputs);
  std::optional<array> layouts;
  bool dense = std::all_of(
      inputs.begin(), inputs.begin() + 4,
      [](const array& a) { return a.flags().row_contiguous; });
  if (gather) {
    dense &= std::all_of(inputs.begin() + 4, inputs.end(), [](const array& a) {
      return a.flags().row_contiguous || a.data_size() == 1;
    });
  }
  if (inner && !dense) {
    layouts = describe_views(bindings);
  }
  // Empty MLX arrays have no allocation. For K=0 the kernel only writes zeros.
  for (auto& a : bindings) {
    if (!a.size()) {
      a = out;
    }
  }
  const auto& lhs = gather ? bindings[4] : out;
  const auto& rhs = gather ? bindings[5] : out;
  constexpr uint32_t width = 128;
  constexpr uint32_t waves = width / 32;
  constexpr uint32_t max_count =
      std::numeric_limits<uint32_t>::max() / width * waves;
  for (size_t first = 0; first < out.size();) {
    const uint32_t count = std::min<size_t>(out.size() - first, max_count);
    hrx::dispatch(
        stream, "qmm_affine4", (count + waves - 1) / waves, width,
        {&bindings[0], &bindings[1], &bindings[2], &bindings[3],
         &lhs, &rhs, layouts ? &*layouts : &out, &out},
        {count, uint32_t(first), uint32_t(first >> 32), rows, columns, inner,
         type, uint32_t(transpose), uint32_t(gather), uint32_t(w.ndim() > 2),
         uint32_t(lhs.data_size() != 1), uint32_t(rhs.data_size() != 1),
         uint32_t(layouts.has_value())});
    first += count;
  }
}

} // namespace

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  affine_qmm(stream(), inputs, out, mode_, bits_, group_size_, transpose_, false);
}

void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  affine_qmm(stream(), inputs, out, mode_, bits_, group_size_, transpose_, true);
}

} // namespace mlx::core
