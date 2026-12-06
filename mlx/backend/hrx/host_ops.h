#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::hrx {

Stream host_stream();
std::vector<array> mapped_inputs(Stream gpu, const std::vector<array>& inputs);

// The CPU evaluator keeps its temporary buffers until the CPU writes finish.
// Give it a CPU output descriptor as some primitives read its stream.
template <class Op, class... Args>
void eval_on_cpu(
    Stream gpu,
    const std::vector<array>& inputs,
    array& out,
    Args&&... args) {
  auto op = std::make_shared<Op>(host_stream(), std::forward<Args>(args)...);
  array result(
      out.shape(), out.dtype(), std::move(op), mapped_inputs(gpu, inputs));
  result.eval();
  out.copy_shared_buffer(result);
}

} // namespace mlx::core::hrx
