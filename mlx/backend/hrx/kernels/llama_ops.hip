#include <stddef.h>

extern "C" __attribute__((device, const)) float __ocml_sin_f32(float);
extern "C" __attribute__((device, const)) float __ocml_cos_f32(float);

namespace {

constexpr unsigned block_width = 256;
constexpr unsigned wave_width = 32;

__attribute__((device)) unsigned element_index() {
  return __builtin_amdgcn_workgroup_id_x() * block_width +
      __builtin_amdgcn_workitem_id_x();
}

__attribute__((device)) float exp_f32(float x) {
  return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

__attribute__((device)) float wave_sum(float value, unsigned lane) {
  for (unsigned step = wave_width / 2; step; step /= 2) {
    unsigned other = __builtin_amdgcn_ds_bpermute(
        (lane ^ step) * sizeof(float), __builtin_bit_cast(unsigned, value));
    value += __builtin_bit_cast(float, other);
  }
  return value;
}

} // namespace

extern "C" __attribute__((global)) void multiply_f32(
    const float* a,
    const float* b,
    float* out,
    unsigned count) {
  unsigned i = element_index();
  if (i < count) {
    out[i] = a[i] * b[i];
  }
}

namespace {

template <typename T>
__attribute__((device)) void sigmoid(
    const T* x,
    T* out,
    unsigned count) {
  unsigned i = element_index();
  if (i < count) {
    float v = x[i];
    float z = exp_f32(-__builtin_fabsf(v));
    out[i] = (v >= 0.0f ? 1.0f : z) / (1.0f + z);
  }
}

template <typename T>
__attribute__((device)) void rms_norm(
    const T* x,
    const T* weight,
    T* out,
    unsigned dims,
    unsigned weight_stride,
    float eps) {
  unsigned tid = __builtin_amdgcn_workitem_id_x();
  unsigned lane = tid % wave_width;
  size_t row = size_t(__builtin_amdgcn_workgroup_id_x()) * dims;
  float sum = 0.0f;
  for (unsigned i = tid; i < dims; i += block_width) {
    float v = x[row + i];
    sum = __builtin_fmaf(v, v, sum);
  }
  sum = wave_sum(sum, lane);
  __attribute__((shared)) float partial[block_width / wave_width];
  if (lane == 0) {
    partial[tid / wave_width] = sum;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  sum = wave_sum(lane < block_width / wave_width ? partial[lane] : 0.0f, lane);
  float inv_rms = __builtin_amdgcn_rsqf(sum / dims + eps);
  for (unsigned i = tid; i < dims; i += block_width) {
    // MLX rounds the normalized value to the output dtype before weighting.
    T normalized = static_cast<T>(float(x[row + i]) * inv_rms);
    out[row + i] = float(normalized) * float(weight[i * weight_stride]);
  }
}

struct RopeParams {
  unsigned count;
  unsigned dims;
  unsigned half_rotary;
  unsigned seq_len;
  unsigned traditional;
  unsigned custom_freqs;
  unsigned unsigned_offset;
  float scale;
  float log2_inv_base;
};

template <typename T>
__attribute__((device)) void rope(
    const T* x,
    const unsigned* offset,
    const float* freqs,
    T* out,
    RopeParams p) {
  unsigned i = element_index();
  if (i >= p.count) {
    return;
  }
  // Each rotated pair takes one item. Each trailing feature takes one item.
  unsigned row = i / (p.dims - p.half_rotary);
  unsigned j = i % (p.dims - p.half_rotary);
  size_t start = size_t(row) * p.dims;
  if (j >= p.half_rotary) {
    out[start + p.half_rotary + j] = x[start + p.half_rotary + j];
    return;
  }
  float position = p.unsigned_offset ? float(offset[0]) : float(int(offset[0]));
  float inv_freq = p.custom_freqs ? 1.0f / freqs[j]
                                  : __builtin_amdgcn_exp2f(j * p.log2_inv_base);
  float theta = ((position + float(row % p.seq_len)) * p.scale) * inv_freq;
  float s = __ocml_sin_f32(theta);
  float c = __ocml_cos_f32(theta);
  auto first = start + (p.traditional ? 2 * j : j);
  auto second = first + (p.traditional ? 1 : p.half_rotary);
  float a = x[first];
  float b = x[second];
  out[first] = a * c - b * s;
  out[second] = a * s + b * c;
}

struct AttentionParams {
  unsigned dims;
  unsigned tokens;
  unsigned heads_per_kv;
  unsigned q_head_stride;
  unsigned k_head_stride;
  unsigned k_time_stride;
  unsigned v_head_stride;
  unsigned v_time_stride;
  float scale;
};

template <typename T>
__attribute__((device)) void attention_decode(
    const T* q,
    const T* k,
    const T* v,
    T* out,
    AttentionParams p) {
  unsigned head = __builtin_amdgcn_workgroup_id_x();
  unsigned lane = __builtin_amdgcn_workitem_id_x();
  size_t kv_head = head / p.heads_per_kv;
  q += size_t(head) * p.q_head_stride;
  k += kv_head * p.k_head_stride;
  v += kv_head * p.v_head_stride;
  out += size_t(head) * p.dims;

  // One wave owns a query head. Online softmax keeps its output in registers.
  constexpr unsigned features_per_lane = 256 / wave_width;
  float query[features_per_lane];
  float weighted[features_per_lane] = {};
  for (unsigned j = 0; j < features_per_lane; ++j) {
    unsigned d = j * wave_width + lane;
    query[j] = d < p.dims ? p.scale * float(q[d]) : 0.0f;
  }
  float max_score = -__builtin_inff();
  float mass = 0.0f;
  for (unsigned t = 0; t < p.tokens; ++t) {
    const auto* key = k + size_t(t) * p.k_time_stride;
    const auto* value = v + size_t(t) * p.v_time_stride;
    float dot = 0.0f;
    for (unsigned j = 0; j < features_per_lane; ++j) {
      unsigned d = j * wave_width + lane;
      if (d < p.dims) {
        dot = __builtin_fmaf(query[j], float(key[d]), dot);
      }
    }
    float score = wave_sum(dot, lane);
    if (score == -__builtin_inff()) {
      continue;
    }
    float next_max = __builtin_fmaxf(max_score, score);
    float carry = exp_f32(max_score - next_max);
    float weight = exp_f32(score - next_max);
    mass = carry * mass + weight;
    for (unsigned j = 0; j < features_per_lane; ++j) {
      unsigned d = j * wave_width + lane;
      if (d < p.dims) {
        weighted[j] = carry * weighted[j] + weight * float(value[d]);
      }
    }
    max_score = next_max;
  }
  for (unsigned j = 0; j < features_per_lane; ++j) {
    unsigned d = j * wave_width + lane;
    if (d < p.dims) {
      out[d] = mass > 0.0f ? weighted[j] / mass : 0.0f;
    }
  }
}

} // namespace

#define EXPORT_FAST_OPS(T, suffix)                                              \
  extern "C" __attribute__((global)) void sigmoid_##suffix(                     \
      const T* x, T* out, unsigned count) {                                     \
    sigmoid(x, out, count);                                                     \
  }                                                                             \
  extern "C" __attribute__((global)) void rms_norm_##suffix(                    \
      const T* x, const T* w, T* out, unsigned dims, unsigned stride, float eps) { \
    rms_norm(x, w, out, dims, stride, eps);                                     \
  }                                                                             \
  extern "C" __attribute__((global)) void rope_##suffix(                        \
      const T* x, const unsigned* offset, const float* freqs, T* out, RopeParams p) { \
    rope(x, offset, freqs, out, p);                                             \
  }                                                                             \
  extern "C" __attribute__((global)) void attention_decode_##suffix(            \
      const T* q, const T* k, const T* v, T* out, AttentionParams p) {          \
    attention_decode(q, k, v, out, p);                                          \
  }

EXPORT_FAST_OPS(float, f32)
EXPORT_FAST_OPS(__bf16, bf16)
