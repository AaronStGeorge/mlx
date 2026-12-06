#include <stddef.h>
#include <stdint.h>

namespace {

struct MatrixView {
  int64_t offset;
  int64_t row_stride;
  int64_t column_stride;
};

__attribute__((device)) MatrixView matrix_view(
    const int64_t* layouts,
    unsigned slot,
    size_t batch,
    unsigned rows,
    unsigned columns) {
  if (!layouts) {
    return {int64_t(batch) * rows * columns, columns, 1};
  }
  const int64_t* desc = layouts + layouts[slot];
  MatrixView view{desc[0], desc[1], desc[2]};
  const int axes = desc[3];
  for (int i = 0; i < axes && batch; ++i) {
    const size_t extent = desc[4 + 2 * i];
    const int64_t stride = desc[5 + 2 * i];
    if (i + 1 == axes) {
      view.offset += int64_t(batch) * stride;
      break;
    }
    view.offset += int64_t(batch % extent) * stride;
    batch /= extent;
  }
  return view;
}

template <typename T>
__attribute__((device)) void dot(
    const T* x,
    const unsigned* weights,
    const T* scales,
    const T* biases,
    T* out,
    MatrixView xv,
    MatrixView wv,
    MatrixView sv,
    MatrixView bv,
    unsigned column,
    unsigned inner,
    bool transpose,
    unsigned lane) {
  x += xv.offset;
  weights += wv.offset;
  scales += sv.offset;
  biases += bv.offset;
  float sum = 0.0f;
  if (transpose) {
    weights += column * wv.row_stride;
    scales += column * sv.row_stride;
    biases += column * bv.row_stride;
    // Each lane reads one packed word and the eight activations it multiplies.
    for (unsigned word = lane; word < inner / 8; word += 32) {
      unsigned packed = weights[word * wv.column_stride];
      const float scale = scales[(word / 8) * sv.column_stride];
      const float bias = biases[(word / 8) * bv.column_stride];
      T activations[8];
      if (xv.column_stride == 1) {
        __builtin_memcpy(activations, x + 8 * word, sizeof(activations));
      } else {
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
          activations[j] = x[(8 * word + j) * xv.column_stride];
        }
      }
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const float weight = __builtin_fmaf(float(packed & 15), scale, bias);
        sum = __builtin_fmaf(float(activations[j]), weight, sum);
        packed >>= 4;
      }
    }
  } else {
    weights += (column / 8) * wv.column_stride;
    scales += (column / 64) * sv.column_stride;
    biases += (column / 64) * bv.column_stride;
    for (unsigned k = lane; k < inner; k += 32) {
      const unsigned packed = weights[k * wv.row_stride];
      const unsigned q = (packed >> (4 * (column % 8))) & 15;
      const float weight = __builtin_fmaf(
          float(q), float(scales[k * sv.row_stride]), float(biases[k * bv.row_stride]));
      sum = __builtin_fmaf(float(x[k * xv.column_stride]), weight, sum);
    }
  }
#pragma unroll
  for (unsigned step = 16; step; step /= 2) {
    const int other = __builtin_amdgcn_ds_bpermute(
        4 * (lane ^ step), __builtin_bit_cast(int, sum));
    sum += __builtin_bit_cast(float, other);
  }
  if (lane == 0) {
    *out = T(sum);
  }
}

} // namespace

extern "C" __attribute__((global)) void qmm_affine4(
    const void* x,
    const unsigned* weights,
    const void* scales,
    const void* biases,
    const unsigned* lhs_indices,
    const unsigned* rhs_indices,
    const int64_t* layout_buffer,
    void* out,
    unsigned count,
    unsigned first_low,
    unsigned first_high,
    unsigned rows,
    unsigned columns,
    unsigned inner,
    unsigned type,
    unsigned transpose,
    unsigned gather,
    unsigned batched_weights,
    unsigned lhs_step,
    unsigned rhs_step,
    unsigned strided) {
  const unsigned thread = __builtin_amdgcn_workitem_id_x();
  const unsigned lane = thread % 32;
  const unsigned item = __builtin_amdgcn_workgroup_id_x() * 4 + thread / 32;
  if (item >= count) {
    return;
  }
  const size_t index = ((size_t(first_high) << 32) | first_low) + item;
  if (inner == 0) {
    if (lane == 0) {
      if (type == 2) {
        static_cast<float*>(out)[index] = 0.0f;
      } else {
        static_cast<uint16_t*>(out)[index] = 0;
      }
    }
    return;
  }
  const int64_t* layouts = strided ? layout_buffer : nullptr;
  const unsigned column = index % columns;
  const size_t output_row = index / columns;
  const unsigned row = output_row % rows;
  const size_t batch = output_row / rows;
  size_t x_batch = batch;
  size_t w_batch = batched_weights ? batch : 0;
  if (gather) {
    x_batch = lhs_indices[matrix_view(layouts, 4, batch, 1, lhs_step).offset];
    w_batch = rhs_indices[matrix_view(layouts, 5, batch, 1, rhs_step).offset];
  }
  auto xv = matrix_view(layouts, 0, x_batch, rows, inner);
  xv.offset += row * xv.row_stride;
  const unsigned w_rows = transpose ? columns : inner;
  const unsigned w_cols = transpose ? inner : columns;
  const auto wv = matrix_view(layouts, 1, w_batch, w_rows, w_cols / 8);
  const auto sv = matrix_view(layouts, 2, w_batch, w_rows, w_cols / 64);
  const auto bv = matrix_view(layouts, 3, w_batch, w_rows, w_cols / 64);
  auto run = [&](auto scalar) {
    using T = decltype(scalar);
    dot(static_cast<const T*>(x), weights,
        static_cast<const T*>(scales), static_cast<const T*>(biases),
        static_cast<T*>(out) + index, xv, wv, sv, bv, column, inner, transpose, lane);
  };
  if (type == 0) {
    run(__bf16{});
  } else if (type == 1) {
    run(_Float16{});
  } else {
    run(float{});
  }
}
