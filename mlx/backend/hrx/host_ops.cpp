#include "mlx/backend/hrx/host_ops.h"

#include <optional>

#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/transforms.h"

namespace mlx::core {

namespace hrx {

Stream host_stream() {
  static thread_local Stream s = mlx::core::new_stream(Device::cpu);
  // clear_streams() can remove this thread's CPU encoder between evaluations.
  cpu::new_stream(s);
  return s;
}

std::vector<array> mapped_inputs(Stream gpu, const std::vector<array>& inputs) {
  hrx::synchronize(gpu);
  std::vector<array> views;
  views.reserve(inputs.size());
  for (const auto& in : inputs) {
    // The outer graph owns the GPU event. This leaf owns the same mapped data,
    // including view offsets and strides, after the stream has completed.
    auto& view = views.emplace_back(
        in.shape(), in.dtype(), nullptr, std::vector<array>{});
    view.copy_shared_buffer(in);
    view.set_status(array::Status::available);
  }
  return views;
}

} // namespace hrx

void Arange::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Arange>(stream(), inputs, out, start_, stop_, step_);
}

void ArgReduce::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<ArgReduce>(stream(), inputs, out, reduce_type_, axis_);
}

void ArgSort::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<ArgSort>(stream(), inputs, out, axis_);
}

void AsType::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<AsType>(stream(), inputs, out, dtype_);
}

void Broadcast::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void BroadcastAxes::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Contiguous::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Contiguous>(stream(), inputs, out, allow_col_major_);
}

void Equal::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Equal>(stream(), inputs, out, equal_nan_);
}

void Flatten::eval_gpu(const std::vector<array>& inputs, array& out) {
  Reshape(stream(), out.shape()).eval_gpu(inputs, out);
}

void FloorDivide::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<FloorDivide>(stream(), inputs, out);
}

void Full::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Full>(stream(), inputs, out);
}

void Gather::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Gather>(stream(), inputs, out, axes_, slice_sizes_);
}

void Load::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Load>(
      stream(), inputs, out, reader_, offset_, swap_endianness_);
}

void LogSumExp::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<LogSumExp>(stream(), inputs, out);
}

void NotEqual::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<NotEqual>(stream(), inputs, out);
}

void Select::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Select>(stream(), inputs, out);
}

void StopGradient::eval_gpu(const std::vector<array>& inputs, array& out) {
  eval(inputs, out);
}

void Subtract::eval_gpu(const std::vector<array>& inputs, array& out) {
  hrx::eval_on_cpu<Subtract>(stream(), inputs, out);
}

void Unflatten::eval_gpu(const std::vector<array>& inputs, array& out) {
  Reshape(stream(), out.shape()).eval_gpu(inputs, out);
}

void fast::Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto views = hrx::mapped_inputs(stream(), inputs);
  auto s = hrx::host_stream();
  auto mode = quantization_mode_to_string(mode_);
  std::vector<array> results;
  if (dequantize_) {
    // The CPU implements dequantization as a graph of unpack and scale ops.
    const bool affine = mode_ == QuantizationMode::Affine;
    auto extra = views.size() > 2 ? std::optional{views[2]} : std::nullopt;
    results.push_back(dequantize(
        views[0],
        views[1],
        affine ? extra : std::nullopt,
        group_size_,
        bits_,
        mode,
        affine ? std::nullopt : extra,
        outputs[0].dtype(),
        s));
  } else {
    auto scale = views.size() > 1 ? std::optional{views[1]} : std::nullopt;
    results = quantize(views[0], group_size_, bits_, mode, scale, s);
  }
  mlx::core::eval(results);
  for (size_t i = 0; i < outputs.size(); ++i) {
    outputs[i].copy_shared_buffer(results[i]);
  }
}

} // namespace mlx::core
