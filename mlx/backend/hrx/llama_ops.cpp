#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "mlx/backend/hrx/host_ops.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/fast_primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t block_width = 256;

uint32_t index32(uint64_t n) {
  if (n > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("HRX kernel count or stride exceeds uint32.");
  }
  return static_cast<uint32_t>(n);
}

uint32_t blocks_for(uint32_t n) {
  return n / block_width + (n % block_width != 0);
}

bool supports_dtype(Dtype dtype) {
  return dtype == float32 || dtype == bfloat16;
}

bool is_dense(const array& x) {
  return !x.size() || x.flags().row_contiguous;
}

bool allocate_output(array& out) {
  out.set_data(allocator::malloc(out.nbytes()));
  return out.size() != 0;
}

} // namespace

void Sigmoid::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& x = inputs[0];
  if (!supports_dtype(x.dtype()) || !is_dense(x)) {
    return hrx::eval_on_cpu<Sigmoid>(stream(), inputs, out);
  }
  if (allocate_output(out)) {
    uint32_t n = index32(out.size());
    auto kernel = x.dtype() == bfloat16 ? "sigmoid_bf16" : "sigmoid_f32";
    hrx::dispatch(stream(), kernel, blocks_for(n), block_width, {&x, &out}, {n});
  }
}

namespace fast {

bool RMSNorm::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void RMSNorm::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const auto& x = inputs[0];
  const auto& weight = inputs[1];
  auto& out = outputs[0];
  if (!supports_dtype(x.dtype()) || !is_dense(x) || !is_dense(weight)) {
    throw std::invalid_argument(
        "[rms_norm] HRX requires row-contiguous float32 or bfloat16 inputs.");
  }
  if (allocate_output(out)) {
    uint32_t dims = x.shape(-1);
    hrx::dispatch(
        stream(),
        x.dtype() == bfloat16 ? "rms_norm_bf16" : "rms_norm_f32",
        index32(x.size() / dims),
        block_width,
        {&x, &weight, &out},
        {dims, uint32_t(weight.ndim() != 0), std::bit_cast<uint32_t>(eps_)});
  }
}

bool RoPE::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void RoPE::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const auto& x = inputs[0];
  const auto& offset = inputs[1];
  bool custom_freqs = inputs.size() == 3;
  // The default-frequency path never reads the frequency binding.
  const auto& freqs = custom_freqs ? inputs[2] : x;
  auto& out = outputs[0];
  if (!supports_dtype(x.dtype()) || !is_dense(x) ||
      (custom_freqs && !is_dense(freqs))) {
    throw std::invalid_argument(
        "[rope] HRX requires row-contiguous float32 or bfloat16 input and "
        "row-contiguous frequencies.");
  }
  if (offset.size() != 1) {
    throw std::invalid_argument("[rope] HRX requires a scalar offset.");
  }
  if (allocate_output(out)) {
    uint32_t dims = x.shape(-1);
    uint32_t half_rotary = dims_ / 2;
    uint32_t n = index32((x.size() / dims) * (dims - half_rotary));
    float log2_inv_base = -std::log2(base_) / half_rotary;
    hrx::dispatch(
        stream(),
        x.dtype() == bfloat16 ? "rope_bf16" : "rope_f32",
        blocks_for(n),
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
  // A single right-aligned causal query sees the entire supplied KV prefix.
  bool supported = s.device == Device::gpu && supports_dtype(q.dtype()) &&
      q.shape(0) == 1 && q.shape(2) == 1 && q.shape(1) > 0 &&
      q.shape(3) > 0 && q.shape(3) <= 256 && k.shape(2) > 0 &&
      k.shape(2) == v.shape(2) && q.shape(3) == v.shape(3) && !has_arr_mask &&
      (!has_mask || do_causal) && !has_sinks && window_size == -1 &&
      !is_training && !output_logsumexp;
  if (!supported && force_fused) {
    throw std::invalid_argument(
        "[scaled_dot_product_attention] No fused HRX kernel supports these inputs.");
  }
  return !supported;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const auto& q = inputs[0];
  const auto& k = inputs[1];
  const auto& v = inputs[2];
  auto& out = outputs[0];
  for (const auto& x : inputs) {
    if (x.strides(-1) != 1 && x.shape(-1) != 1) {
      throw std::invalid_argument(
          "[scaled_dot_product_attention] HRX requires contiguous head features.");
    }
  }
  out.set_data(allocator::malloc(out.nbytes()));
  hrx::dispatch(
      stream(),
      q.dtype() == bfloat16 ? "attention_decode_bf16" : "attention_decode_f32",
      uint32_t(q.shape(1)),
      32,
      {&q, &k, &v, &out},
      {uint32_t(q.shape(3)),
       uint32_t(k.shape(2)),
       uint32_t(q.shape(1) / k.shape(1)),
       index32(q.strides(1)),
       index32(k.strides(1)),
       index32(k.strides(2)),
       index32(v.strides(1)),
       index32(v.strides(2)),
       std::bit_cast<uint32_t>(scale_)});
}

} // namespace fast
} // namespace mlx::core
