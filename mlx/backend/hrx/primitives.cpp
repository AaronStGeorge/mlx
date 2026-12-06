#include <algorithm>
#include "mlx/primitives.h"
#include "mlx/backend/common/slicing.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/host_ops.h"

namespace mlx::core {

void Add::eval_gpu(const std::vector<array>& inputs, array& out) {
  const auto& a = inputs[0];
  const auto& b = inputs[1];
  if (out.dtype() != float32 && out.dtype() != bfloat16) {
    return hrx::eval_on_cpu<Add>(stream(), inputs, out);
  }
  if (out.size() && (!a.flags().row_contiguous || !b.flags().row_contiguous)) {
    return hrx::eval_on_cpu<Add>(stream(), inputs, out);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  if (out.dtype() == float32) {
    hrx::add(stream(), a, b, out);
  } else if (out.size()) {
    if (out.size() > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("[add] HRX requires 32-bit indices.");
    }
    const auto count = static_cast<uint32_t>(out.size());
    hrx::dispatch(stream(), "add_bf16", 1 + (count - 1) / 256, 256,
                  {&a, &b, &out}, {count});
  }
}

void Reshape::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& in = inputs[0];
  auto [copy_needed, strides] = prepare_reshape(in, out);
  if (copy_needed) {
    return hrx::eval_on_cpu<Reshape>(stream(), inputs, out, shape_);
  }
  shared_buffer_reshape(in, strides, out);
}

void Slice::eval_gpu(const std::vector<array>& inputs, array& out) {
  slice(inputs[0], out, start_indices_, strides_);
}

void Transpose::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Squeeze::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void ExpandDims::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Concatenate::eval_gpu(const std::vector<array>& inputs, array& out) {
  if ((out.dtype() != float32 && out.dtype() != bfloat16) ||
      out.size() > std::numeric_limits<uint32_t>::max() ||
      std::any_of(inputs.begin(), inputs.end(), [](const array& in) {
        return in.size() && !in.flags().row_contiguous;
      })) {
    return hrx::eval_on_cpu<Concatenate>(stream(), inputs, out, axis_);
  }
  out.set_data(allocator::malloc(out.nbytes()));
  if (!out.size()) {
    return;
  }
  uint32_t inner = 1;
  for (int i = axis_ + 1; i < out.ndim(); ++i) {
    inner *= out.shape(i);
  }
  const uint32_t output_span = inner * out.shape(axis_);
  uint32_t offset = 0;
  for (const auto& in : inputs) {
    if (!in.size()) {
      continue;
    }
    const uint32_t count = in.size();
    const uint32_t input_span = inner * in.shape(axis_);
    constexpr uint32_t width = 256;
    const char* kernel = out.dtype() == float32 ? "concat_f32" : "concat_bf16";
    hrx::dispatch(stream(), kernel, 1 + (count - 1) / width, width,
                  {&in, &out}, {count, input_span, output_span, offset});
    offset += input_span;
  }
}

} // namespace mlx::core
