#include <stddef.h>

extern "C" __attribute__((global)) void cache_update_bf16(
    const unsigned short* src,
    unsigned short* dst,
    unsigned count,
    unsigned tokens,
    unsigned features,
    unsigned first_token,
    unsigned origin,
    int src_head_stride,
    int src_time_stride,
    int src_feature_stride,
    unsigned dst_head_stride,
    unsigned dst_time_stride,
    unsigned dst_feature_stride) {
  const unsigned i = __builtin_amdgcn_workgroup_id_x() * 256 +
      __builtin_amdgcn_workitem_id_x();
  if (i >= count) {
    return;
  }

  const unsigned row = i / features;
  const unsigned head = row / tokens;
  const unsigned token = row % tokens;
  const unsigned feature = i % features;
  const auto source = origin + ptrdiff_t(head) * src_head_stride +
      ptrdiff_t(token) * src_time_stride + ptrdiff_t(feature) * src_feature_stride;
  const auto dest = size_t(head) * dst_head_stride +
      size_t(first_token + token) * dst_time_stride + size_t(feature) * dst_feature_stride;
  dst[dest] = src[source];
}
