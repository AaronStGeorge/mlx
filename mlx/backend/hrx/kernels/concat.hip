template <typename T>
__attribute__((device)) void concat(
    const T* input,
    T* output,
    unsigned count,
    unsigned input_span,
    unsigned output_span,
    unsigned output_offset) {
  const unsigned i =
      __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i < count) {
    const unsigned dest = (i / input_span) * output_span + output_offset + i % input_span;
    output[dest] = input[i];
  }
}

extern "C" __attribute__((global)) void concat_f32(
    const float* input, float* output, unsigned count,
    unsigned input_span, unsigned output_span, unsigned output_offset) {
  concat(input, output, count, input_span, output_span, output_offset);
}

extern "C" __attribute__((global)) void concat_bf16(
    const unsigned short* input, unsigned short* output, unsigned count,
    unsigned input_span, unsigned output_span, unsigned output_offset) {
  concat(input, output, count, input_span, output_span, output_offset);
}

extern "C" __attribute__((global)) void add_bf16(
    const __bf16* a, const __bf16* b, __bf16* output, unsigned count) {
  const unsigned i =
      __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i < count) {
    output[i] = static_cast<float>(a[i]) + static_cast<float>(b[i]);
  }
}
