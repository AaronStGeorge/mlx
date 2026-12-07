#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/tensor_layout.h"
#include "mlx/fast_primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t block_width = 256;

uint32_t count32(size_t n, const char* primitive, const array& a) {
  if (!std::in_range<uint32_t>(n)) {
    throw hrx::unsupported_tensor(primitive, a, "requires a 32-bit index");
  }
  return static_cast<uint32_t>(n);
}

bool supports_dtype(Dtype dtype) {
  return dtype == float16 || dtype == bfloat16 || dtype == float32;
}

const char*
format_root(Dtype dtype, const char* f32, const char* f16, const char* bf16) {
  return dtype == float32 ? f32 : (dtype == float16 ? f16 : bf16);
}

bool allocate_output(array& out) {
  out.set_data(allocator::malloc(out.nbytes()));
  return out.size() != 0;
}

array attention_layout(const array& a, Stream stream) {
  if ((a.strides(-1) == 1 || a.shape(-1) == 1) &&
      std::in_range<uint32_t>(a.strides(1)) &&
      std::in_range<uint32_t>(a.strides(2))) {
    return a;
  }
  return hrx::row_contiguous(a, stream);
}

} // namespace

void Sigmoid::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (!supports_dtype(out.dtype())) {
    throw hrx::unsupported_tensor(
        "Sigmoid", out, "requires float16, bfloat16 or float32");
  }
  if (allocate_output(out)) {
    const auto x = hrx::row_contiguous(inputs[0], stream());
    const auto n = count32(out.size(), "Sigmoid", out);
    hrx::dispatch(
        stream(),
        format_root(x.dtype(), "sigmoid_f32", "sigmoid_f16", "sigmoid_bf16"),
        hrx::grid_stride_groups(n, block_width),
        block_width,
        {&x, &out},
        {n});
  }
}

namespace fast {

bool RMSNorm::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void RMSNorm::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& out = outputs[0];
  if (!supports_dtype(out.dtype())) {
    throw hrx::unsupported_tensor(
        "RMSNorm", out, "requires float16, bfloat16 or float32");
  }
  if (!allocate_output(out)) {
    return;
  }
  const auto x = hrx::row_contiguous(inputs[0], stream());
  const auto weight = hrx::row_contiguous(inputs[1], stream());
  const uint32_t dims = x.shape(-1);
  const size_t rows = x.size() / dims;
  constexpr uint32_t max_rows =
      std::numeric_limits<int32_t>::max() / block_width;
  for (size_t first = 0; first < rows;) {
    const uint32_t count = std::min<size_t>(rows - first, max_rows);
    const size_t offset = first * dims;
    hrx::dispatch(
        stream(),
        format_root(x.dtype(), "rms_norm_f32", "rms_norm_f16", "rms_norm_bf16"),
        count,
        block_width,
        {&x, &weight, &out},
        {dims, uint32_t(weight.ndim() != 0), std::bit_cast<uint32_t>(eps_)},
        {offset, 0, offset});
    first += count;
  }
}

bool RoPE::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void RoPE::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const auto& offset = inputs[1];
  auto& out = outputs[0];
  if (!supports_dtype(out.dtype()) || offset.size() != 1) {
    throw hrx::unsupported_tensor(
        "RoPE",
        out,
        "requires float16, bfloat16 or float32 and a scalar offset");
  }
  if (!allocate_output(out)) {
    return;
  }
  const auto x = hrx::row_contiguous(inputs[0], stream());
  const bool custom_freqs = inputs.size() == 3;
  const auto freqs =
      custom_freqs ? hrx::row_contiguous(inputs[2], stream()) : x;
  const uint32_t dims = x.shape(-1);
  const uint32_t half_rotary = dims_ / 2;
  const auto n = count32((x.size() / dims) * (dims - half_rotary), "RoPE", x);
  const float log2_inv_base = -std::log2(base_) / half_rotary;
  hrx::dispatch(
      stream(),
      format_root(x.dtype(), "rope_f32", "rope_f16", "rope_bf16"),
      hrx::grid_stride_groups(n, block_width),
      block_width,
      {&x, &offset, &freqs, &out},
      {n,
       dims,
       half_rotary,
       uint32_t(x.shape(-2)),
       uint32_t(traditional_),
       uint32_t(custom_freqs),
       uint32_t(offset.dtype() == uint32),
       std::bit_cast<uint32_t>(forward_ ? scale_ : -scale_),
       std::bit_cast<uint32_t>(log2_inv_base)});
}

bool ScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    int window_size,
    bool is_training,
    bool output_logsumexp,
    bool force_fused,
    Stream s) {
  if (s.device == Device::cpu && !force_fused) {
    return true;
  }
  if (s.device == Device::cpu || !supports_dtype(q.dtype()) ||
      q.shape(0) != 1 || q.shape(1) == 0 || k.shape(1) == 0 ||
      q.shape(3) == 0 || q.shape(3) > 256 || k.shape(2) == 0 ||
      k.shape(2) != v.shape(2) || q.shape(3) != v.shape(3) || has_arr_mask ||
      (has_mask && !do_causal) || has_sinks || window_size != -1 ||
      is_training || output_logsumexp) {
    throw hrx::unsupported_tensor(
        "ScaledDotProductAttention",
        q,
        "requires float16, bfloat16 or float32, batch size one, matching head widths of at most 256, and causal or unmasked inference");
  }
  return false;
}

bool ScaledDotProductAttention::supports_bool_mask() {
  return false;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& out = outputs[0];
  if (!allocate_output(out)) {
    return;
  }
  const auto q = attention_layout(inputs[0], stream());
  const auto k = attention_layout(inputs[1], stream());
  const auto v = attention_layout(inputs[2], stream());
  const bool half = q.itemsize() == 2;
  const bool tiled = half && q.shape(3) == 128 && k.shape(2) >= 8;
  const uint32_t width = tiled ? 128 : 32;
  const size_t rows = size_t(q.shape(1)) * q.shape(2);
  if (rows > std::numeric_limits<int32_t>::max() / width) {
    throw hrx::unsupported_tensor(
        "ScaledDotProductAttention", q, "query positions exceed a single grid");
  }
  hrx::dispatch(
      stream(),
      tiled
          ? format_root(
                q.dtype(),
                "attention_f32",
                "attention_f16_128",
                "attention_bf16_128")
          : format_root(
                q.dtype(), "attention_f32", "attention_f16", "attention_bf16"),
      rows,
      width,
      {&q, &k, &v, &out},
      {uint32_t(q.shape(3)),
       uint32_t(q.shape(2)),
       uint32_t(k.shape(2)),
       uint32_t(q.shape(1) / k.shape(1)),
       count32(q.strides(1), "ScaledDotProductAttention", q),
       count32(q.strides(2), "ScaledDotProductAttention", q),
       count32(k.strides(1), "ScaledDotProductAttention", k),
       count32(k.strides(2), "ScaledDotProductAttention", k),
       count32(v.strides(1), "ScaledDotProductAttention", v),
       count32(v.strides(2), "ScaledDotProductAttention", v),
       uint32_t(do_causal_),
       std::bit_cast<uint32_t>(scale_)});
}

} // namespace fast
} // namespace mlx::core
