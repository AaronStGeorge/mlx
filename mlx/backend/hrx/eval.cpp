#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/primitives.h"

namespace mlx::core::gpu {

void init() {}

void new_stream(Stream s) {
  hrx::new_stream(s, false);
}

void new_thread_unsafe_stream(Stream s) {
  hrx::new_stream(s, true);
}

void eval(array& arr) {
  auto outputs = arr.outputs();
  arr.primitive().eval_gpu(arr.inputs(), outputs);
}

void finalize(Stream s) {
  hrx::finalize(s);
}

void synchronize(Stream s) {
  hrx::synchronize(s);
}

void clear_streams() {
  hrx::clear_streams();
}

} // namespace mlx::core::gpu
