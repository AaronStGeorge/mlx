#include <stddef.h>
#include <stdint.h>

namespace {

constexpr unsigned wave_width = 32;
constexpr unsigned block_width = 256;

__attribute__((device)) unsigned element_index() {
  return __builtin_amdgcn_workgroup_id_x() * block_width +
      __builtin_amdgcn_workitem_id_x();
}

template <bool maximum>
__attribute__((device)) float wave_reduce(float value, unsigned lane) {
  for (unsigned step = wave_width / 2; step; step /= 2) {
    unsigned bits = __builtin_amdgcn_ds_bpermute(
        (lane ^ step) * sizeof(float), __builtin_bit_cast(unsigned, value));
    float other = __builtin_bit_cast(float, bits);
    value = maximum ? __builtin_fmaxf(value, other) : value + other;
  }
  return value;
}

__attribute__((device)) float exp_f32(float x) {
  return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

template <typename T>
__attribute__((device)) void softmax(const T* x, T* out, unsigned columns) {
  const unsigned lane = __builtin_amdgcn_workitem_id_x();
  const size_t row = size_t(__builtin_amdgcn_workgroup_id_x()) * columns;
  float maximum = -__builtin_inff();
  for (unsigned i = lane; i < columns; i += wave_width) {
    maximum = __builtin_fmaxf(maximum, float(x[row + i]));
  }
  maximum = wave_reduce<true>(maximum, lane);
  float sum = 0.0f;
  for (unsigned i = lane; i < columns; i += wave_width) {
    sum += exp_f32(float(x[row + i]) - maximum);
  }
  float scale = 1.0f / wave_reduce<false>(sum, lane);
  for (unsigned i = lane; i < columns; i += wave_width) {
    out[row + i] = exp_f32(float(x[row + i]) - maximum) * scale;
  }
}

__attribute__((device)) void barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

__attribute__((device)) unsigned sort_key(float value) {
  if (__builtin_isnan(value)) {
    return UINT32_MAX;
  }
  // Merge signed zero and flip the IEEE sign ordering for unsigned comparison.
  unsigned bits = __builtin_bit_cast(unsigned, value == 0.0f ? 0.0f : value);
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

template <typename T>
__attribute__((device)) void argpartition(
    const T* x,
    unsigned* out,
    unsigned columns) {
  const unsigned tid = __builtin_amdgcn_workitem_id_x();
  const size_t row = size_t(__builtin_amdgcn_workgroup_id_x()) * columns;
  // A sorted row satisfies every kth partition. The low word breaks score
  // ties by expert index, including at the cutoff for the selected experts.
  __attribute__((shared)) uint64_t entries[block_width];
  entries[tid] = tid < columns
      ? (uint64_t(sort_key(float(x[row + tid]))) << 32) | tid
      : UINT64_MAX;
  barrier();
  for (unsigned span = 2; span / 2 < columns; span *= 2) {
    for (unsigned stride = span / 2; stride; stride /= 2) {
      const unsigned peer = tid ^ stride;
      if (tid < peer) {
        uint64_t a = entries[tid], b = entries[peer];
        if ((tid & span) ? a < b : a > b) {
          entries[tid] = b;
          entries[peer] = a;
        }
      }
      barrier();
    }
  }
  if (tid < columns) {
    out[row + tid] = static_cast<unsigned>(entries[tid]);
  }
}

template <typename T>
__attribute__((device)) void gather(
    const T* x,
    const unsigned* indices,
    T* out,
    unsigned count,
    unsigned columns,
    unsigned selected,
    unsigned index_row,
    unsigned index_column) {
  const unsigned i = element_index();
  if (i < count) {
    const size_t row = i / selected;
    const size_t col = i % selected;
    const unsigned expert = indices[row * index_row + col * index_column];
    out[i] = expert < columns ? x[row * columns + expert] : T(0);
  }
}

template <typename T>
__attribute__((device)) void sum_axis(
    const T* x,
    T* out,
    unsigned count,
    unsigned axis_size,
    unsigned inner) {
  const unsigned i = element_index();
  if (i < count) {
    const size_t offset = size_t(i / inner) * axis_size * inner + i % inner;
    float sum = 0.0f;
    for (unsigned j = 0; j < axis_size; ++j) {
      sum += float(x[offset + size_t(j) * inner]);
    }
    out[i] = sum;
  }
}

template <bool multiply, typename T>
__attribute__((device)) void binary(
    const T* a,
    const T* b,
    T* out,
    unsigned count,
    unsigned columns,
    unsigned a_row,
    unsigned a_column,
    unsigned b_row,
    unsigned b_column) {
  const unsigned i = element_index();
  if (i < count) {
    const size_t row = i / columns;
    const size_t col = i % columns;
    const float left = float(a[row * a_row + col * a_column]);
    const float right = float(b[row * b_row + col * b_column]);
    out[i] = multiply ? left * right : left / right;
  }
}

} // namespace

#define KERNEL extern "C" __attribute__((global))

#define ROUTER_BINARY(T, suffix, name, multiply)                              \
  KERNEL void router_##name##_##suffix(                                       \
      const T* a, const T* b, T* out, unsigned count, unsigned columns,       \
      unsigned a_row, unsigned a_column, unsigned b_row, unsigned b_column) { \
    binary<multiply>(                                                         \
        a, b, out, count, columns, a_row, a_column, b_row, b_column);         \
  }

#define ROUTER_KERNELS(T, suffix)                                               \
  KERNEL void router_softmax_##suffix(const T* x, T* out, unsigned columns) {   \
    softmax(x, out, columns);                                                   \
  }                                                                             \
  KERNEL void router_argpartition_##suffix(                                     \
      const T* x, unsigned* out, unsigned columns) {                            \
    argpartition(x, out, columns);                                              \
  }                                                                             \
  KERNEL void router_gather_##suffix(                                           \
      const T* x, const unsigned* indices, T* out, unsigned count,              \
      unsigned columns, unsigned selected, unsigned index_row,                  \
      unsigned index_column) {                                                  \
    gather(x, indices, out, count, columns, selected, index_row, index_column);  \
  }                                                                             \
  KERNEL void router_sum_##suffix(                                              \
      const T* x, T* out, unsigned count, unsigned axis_size, unsigned inner) { \
    sum_axis(x, out, count, axis_size, inner);                                  \
  }                                                                             \
  ROUTER_BINARY(T, suffix, multiply, true)                                      \
  ROUTER_BINARY(T, suffix, divide, false)

ROUTER_KERNELS(float, f32)
ROUTER_KERNELS(_Float16, f16)
ROUTER_KERNELS(__bf16, bf16)
