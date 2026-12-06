#include <stddef.h>

using Float4 = float __attribute__((ext_vector_type(4)));

// Each gfx1151 wave reads one row of the stored [N,K] weights.
extern "C" __attribute__((global)) void matvec_f32(
    const float* x,
    const float* weights,
    float* output,
    unsigned columns,
    unsigned rows,
    unsigned first_row) {
  const unsigned thread = __builtin_amdgcn_workitem_id_x();
  const unsigned lane = thread % 32;
  const unsigned row =
      first_row + __builtin_amdgcn_workgroup_id_x() * 4 + thread / 32;
  if (row >= rows) {
    return;
  }
  const float* weight = weights + static_cast<size_t>(row) * columns;
  const unsigned vectors = columns / 4;
  Float4 partial{};
  for (unsigned i = lane; i < vectors; i += 32) {
    Float4 xv, wv;
    // MLX views can start at any float, including inside a 16-byte vector.
    __builtin_memcpy(&xv, x + 4 * i, sizeof(xv));
    __builtin_memcpy(&wv, weight + 4 * i, sizeof(wv));
    partial = __builtin_elementwise_fma(xv, wv, partial);
  }
  float sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  const unsigned tail = 4 * vectors + lane;
  if (tail < columns) {
    sum = __builtin_fmaf(x[tail], weight[tail], sum);
  }
#pragma unroll
  for (unsigned distance = 16; distance; distance /= 2) {
    const int other = __builtin_amdgcn_ds_bpermute(
        4 * (lane ^ distance), __builtin_bit_cast(int, sum));
    sum += __builtin_bit_cast(float, other);
  }
  if (!lane) {
    output[row] = sum;
  }
}
