#include <algorithm>
#include <limits>
#include <optional>

#include "mlx/backend/hrx/quantized.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/tensor_layout.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

bool supported_quant_type(Dtype type) {
  return type == float16 || type == float32 || type == bfloat16;
}

uint32_t quant_type(Dtype type) {
  return type == float32 ? 2 : (type == float16 ? 1 : 0);
}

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
        {-low,
         matrix_dims == 2 ? a.strides(-2) : 0,
         matrix_dims ? a.strides(-1) : 0,
         0});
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

bool dense_qmm_inputs(const std::vector<array>& inputs) {
  auto dense = [](const array& a) { return a.flags().row_contiguous; };
  auto dense_or_scalar = [&](const array& a) {
    return dense(a) || a.data_size() == 1;
  };
  return std::all_of(inputs.begin(), inputs.begin() + 4, dense) &&
      std::all_of(inputs.begin() + 4, inputs.end(), dense_or_scalar);
}

bool matching_scale_rows(const std::vector<array>& inputs) {
  return inputs[2].ndim() == inputs[1].ndim() &&
      inputs[2].shape(-2) == inputs[1].shape(-2);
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
  const char* primitive = gather ? "GatherQMM" : "QuantizedMatmul";
  if (mode != QuantizationMode::Affine || bits != 4 || group_size != 64) {
    throw hrx::unsupported_tensor(
        primitive, out, "requires affine 4-bit weights with group size 64");
  }
  if (!supported_quant_type(out.dtype())) {
    throw hrx::unsupported_tensor(
        primitive, out, "requires float16, bfloat16 or float32");
  }
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  const auto& scales = inputs[2];
  if (!matching_scale_rows(inputs)) {
    throw hrx::unsupported_tensor(
        primitive,
        w,
        "requires matching weight and scale batch and row dimensions");
  }
  out.set_data(allocator::malloc(out.nbytes()));
  if (!out.size()) {
    return;
  }

  const uint32_t rows = x.ndim() >= 2 ? x.shape(-2) : 1;
  const uint32_t columns = out.shape(-1);
  const uint32_t inner = x.size() && w.size() ? x.shape(-1) : 0;
  const uint32_t type = quant_type(out.dtype());
  const bool dense = dense_qmm_inputs(inputs);
  constexpr uint32_t width = 128;
  constexpr uint32_t waves = width / 32;
  // The gfx1151 Loom target limits the physical X grid to INT32_MAX workitems.
  constexpr uint32_t max_count =
      std::numeric_limits<int32_t>::max() / width * waves;
  if (dense && transpose && !gather && out.dtype() == float16 &&
      out.size() == columns && columns % waves == 0 && x.offset() % 16 == 0 &&
      (inner == 4096 || inner == 14336)) {
    hrx::dispatch(
        stream,
        "qmv_affine4_f16",
        columns / waves,
        width,
        {&x, &w, &scales, &inputs[3], &out},
        {},
        {},
        {{"K", inner}});
    return;
  }

  if (dense && transpose && out.dtype() == bfloat16 && rows == 1 &&
      (gather || out.size() == columns) && columns % waves == 0 &&
      x.offset() % 16 == 0 && out.size() <= max_count &&
      (inner == 768 || inner == 2048 || inner == 4096)) {
    const auto& lhs = gather ? inputs[4] : out;
    const auto& rhs = gather ? inputs[5] : out;
    hrx::dispatch(
        stream,
        "qmv_affine4_bf16",
        out.size() / waves,
        width,
        {&x, &w, &scales, &inputs[3], &lhs, &rhs, &out},
        {columns,
         uint32_t(gather),
         uint32_t(lhs.data_size() != 1),
         uint32_t(rhs.data_size() != 1)},
        {},
        {{"K", inner}});
    return;
  }

  std::vector<array> bindings(inputs);
  std::optional<array> layouts;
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
  for (size_t first = 0; first < out.size();) {
    const uint32_t count = std::min<size_t>(out.size() - first, max_count);
    hrx::dispatch(
        stream,
        "qmm_affine4",
        (count + waves - 1) / waves,
        width,
        {&bindings[0],
         &bindings[1],
         &bindings[2],
         &bindings[3],
         &lhs,
         &rhs,
         layouts ? &*layouts : &out,
         &out},
        {count,
         uint32_t(first),
         uint32_t(first >> 32),
         rows,
         columns,
         inner,
         type,
         uint32_t(transpose),
         uint32_t(gather),
         uint32_t(w.ndim() > 2),
         uint32_t(lhs.data_size() != 1),
         uint32_t(rhs.data_size() != 1),
         uint32_t(layouts.has_value())});
    first += count;
  }
}

} // namespace

bool hrx::can_pair_gather_qmm(const array& first, const array& second) {
  if (first.dtype() != bfloat16 || second.dtype() != bfloat16 ||
      typeid(first.primitive()) != typeid(GatherQMM) ||
      typeid(second.primitive()) != typeid(GatherQMM) ||
      first.primitive().stream() != second.primitive().stream() ||
      first.shape() != second.shape() || !first.size() ||
      first.size() > INT32_MAX / 128 * 2 || first.shape(-1) % 4) {
    return false;
  }
  const auto eligible = [](const array& out) {
    auto [group_size, bits, mode, transpose, left_sorted, right_sorted] =
        static_cast<const GatherQMM&>(out.primitive()).state();
    return transpose && mode == QuantizationMode::Affine && bits == 4 &&
        group_size == 64;
  };
  if (!eligible(first) || !eligible(second)) {
    return false;
  }
  const auto& a = first.inputs();
  const auto& b = second.inputs();
  // A later input can depend on the first output. Its layout is available
  // only after its producer has run.
  if (std::any_of(b.begin(), b.end(), [](const array& in) {
        return in.status() == array::Status::unscheduled;
      })) {
    return false;
  }
  const auto& x = a[0];
  return x.id() == b[0].id() && a[5].id() == b[5].id() &&
      x.size() == 2048 && x.shape(-1) == 2048 && x.offset() % 16 == 0 &&
      matching_scale_rows(a) && matching_scale_rows(b) &&
      dense_qmm_inputs(a) && dense_qmm_inputs(b);
}

void hrx::eval_gather_qmm_pair(array& first, array& second) {
  const auto& a = first.inputs();
  const auto& b = second.inputs();
  first.set_data(allocator::malloc(first.nbytes()));
  second.set_data(allocator::malloc(second.nbytes()));
  dispatch(
      first.primitive().stream(),
      "qmv_affine4_bf16_pair",
      first.size() / 2,
      128,
      {&a[0], &a[1], &a[2], &a[3], &a[4], &first,
       &b[1], &b[2], &b[3], &b[4], &second, &a[5]},
      {uint32_t(first.shape(-1)),
       uint32_t(a[4].data_size() != 1),
       uint32_t(b[4].data_size() != 1),
       uint32_t(a[5].data_size() != 1)},
      {},
      {{"K", a[0].shape(-1)}});
}

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  affine_qmm(
      stream(), inputs, out, mode_, bits_, group_size_, transpose_, false);
}

void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  affine_qmm(
      stream(), inputs, out, mode_, bits_, group_size_, transpose_, true);
}

void fast::Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& out = outputs[0];
  const auto dtype = dequantize_ ? out.dtype() : inputs[0].dtype();
  const auto count = dequantize_ ? out.size() : outputs[1].size();
  if (mode_ != QuantizationMode::Affine || bits_ != 4 || group_size_ % 8 != 0 ||
      !supported_quant_type(dtype) ||
      (dequantize_ && inputs[2].dtype() != dtype) ||
      count > std::numeric_limits<uint32_t>::max()) {
    throw hrx::unsupported_tensor(
        "Quantize",
        inputs[0],
        "requires affine 4-bit groups divisible by eight, matching floating types, and a 32-bit grid");
  }
  for (auto& a : outputs) {
    a.set_data(allocator::malloc(a.nbytes()));
  }
  if (!count) {
    return;
  }

  const auto input = hrx::row_contiguous(inputs[0], stream());
  constexpr uint32_t width = 256;
  const uint32_t groups = hrx::grid_stride_groups(count, width);
  if (dequantize_) {
    const auto scales = hrx::row_contiguous(inputs[1], stream());
    const auto biases = hrx::row_contiguous(inputs[2], stream());
    hrx::dispatch(
        stream(),
        "dequantize_affine4",
        groups,
        width,
        {&input, &scales, &biases, &out},
        {uint32_t(count), uint32_t(group_size_), quant_type(dtype)});
  } else {
    hrx::dispatch(
        stream(),
        "quantize_affine4",
        groups,
        width,
        {&input, &out, &outputs[1], &outputs[2]},
        {uint32_t(count), uint32_t(group_size_), quant_type(dtype)});
  }
}

} // namespace mlx::core
