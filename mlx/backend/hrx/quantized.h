#pragma once

namespace mlx::core {
class array;

namespace hrx {
bool can_pair_gather_qmm(const array& first, const array& second);
void eval_gather_qmm_pair(array& first, array& second);
} // namespace hrx
} // namespace mlx::core
