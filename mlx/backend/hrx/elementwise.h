#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::hrx {

void eval_pointwise(
    Primitive& primitive,
    const std::vector<array>& inputs,
    array& out);

// Materialize in logical row order. The output can have a different shape.
void copy_contiguous(const array& in, array& out, Stream stream);

void eval_arange(Stream stream, double start, double step, array& out);

} // namespace mlx::core::hrx
