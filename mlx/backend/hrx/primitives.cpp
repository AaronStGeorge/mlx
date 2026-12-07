// View primitives reuse MLX layout logic and materialize through Loom.

#include "mlx/primitives.h"
#include "mlx/backend/common/slicing.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/hrx/elementwise.h"

namespace mlx::core {

#define HRX_ELEMENTWISE(Op)                                         \
  void Op::eval_gpu(const std::vector<array>& inputs, array& out) { \
    hrx::eval_pointwise(*this, inputs, out);                        \
  }

HRX_ELEMENTWISE(Add)
HRX_ELEMENTWISE(AsType)
HRX_ELEMENTWISE(BitwiseBinary)
HRX_ELEMENTWISE(Divide)
HRX_ELEMENTWISE(Equal)
HRX_ELEMENTWISE(FloorDivide)
HRX_ELEMENTWISE(Greater)
HRX_ELEMENTWISE(GreaterEqual)
HRX_ELEMENTWISE(Less)
HRX_ELEMENTWISE(LessEqual)
HRX_ELEMENTWISE(LogicalAnd)
HRX_ELEMENTWISE(LogicalNot)
HRX_ELEMENTWISE(LogicalOr)
HRX_ELEMENTWISE(Multiply)
HRX_ELEMENTWISE(Negative)
HRX_ELEMENTWISE(NotEqual)
HRX_ELEMENTWISE(Power)
HRX_ELEMENTWISE(Select)
HRX_ELEMENTWISE(Subtract)

#undef HRX_ELEMENTWISE

void Arange::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_arange(stream(), start_, step_, out);
}

void AsStrided::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& in = inputs[0];
  if (in.flags().row_contiguous) {
    eval(in, out);
  } else {
    array packed(in.shape(), in.dtype(), nullptr, {});
    hrx::copy_contiguous(in, packed, stream());
    eval(packed, out);
  }
}

void Broadcast::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void BroadcastAxes::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Contiguous::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& in = inputs[0];
  if (in.flags().row_contiguous ||
      (allow_col_major_ && in.flags().col_contiguous)) {
    out.copy_shared_buffer(in);
  } else {
    hrx::copy_contiguous(in, out, stream());
  }
}

void Copy::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void CustomTransforms::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  eval(inputs, outputs);
}

void Depends::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  eval(inputs, outputs);
}

void ExpandDims::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Flatten::eval_gpu(const std::vector<array>& inputs, array& out) {
  Reshape(stream(), out.shape()).eval_gpu(inputs, out);
}

void Reshape::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& in = inputs[0];
  auto [copy_needed, strides] = prepare_reshape(in, out);
  if (copy_needed) {
    hrx::copy_contiguous(in, out, stream());
  } else {
    shared_buffer_reshape(in, strides, out);
  }
}

void Slice::eval_gpu(const std::vector<array>& inputs, array& out) {
  slice(inputs[0], out, start_indices_, strides_);
}

void Split::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  eval(inputs, outputs);
}

void Squeeze::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void StopGradient::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Transpose::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Unflatten::eval_gpu(const std::vector<array>& inputs, array& out) {
  Reshape(stream(), out.shape()).eval_gpu(inputs, out);
}

void View::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& in = inputs[0];
  if (in.itemsize() == out.itemsize()) {
    out.copy_shared_buffer(in);
    return;
  }
  auto packed = in;
  if (!in.flags().row_contiguous) {
    packed = array(in.shape(), in.dtype(), nullptr, {});
    hrx::copy_contiguous(in, packed, stream());
  }
  auto strides = out.strides();
  auto [_, row_contiguous, col_contiguous] =
      check_contiguity(out.shape(), strides);
  out.copy_shared_buffer(
      packed, strides, {true, row_contiguous, col_contiguous}, out.size());
}

} // namespace mlx::core
