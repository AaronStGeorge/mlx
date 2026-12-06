import unittest

import mlx.core as mx
import numpy as np


@unittest.skipUnless(
    mx.is_available(mx.gpu)
    and mx.device_info(mx.gpu).get("architecture") == "gfx1151",
    "requires the gfx1151 backend",
)
class TestHRXFast(unittest.TestCase):
    def test_bfloat16_rms_norm_rounds_before_weighting(self):
        x = mx.array([1, -2, 3, -4, 5], dtype=mx.bfloat16)
        weight = mx.array([1.5] * 5, dtype=mx.bfloat16)
        result = mx.fast.rms_norm(x, weight, 1e-6, stream=mx.gpu)
        self.assertEqual(result.dtype, mx.bfloat16)
        self.assertEqual(
            result.tolist(),
            [0.451171875, -0.90234375, 1.359375, -1.8046875, 2.265625],
        )

    def test_bfloat16_rope_and_grouped_kv_prefix(self):
        rng = np.random.default_rng(13)

        def samples(shape):
            values = rng.standard_normal(shape, dtype=np.float32)
            return mx.array(values).astype(mx.bfloat16)

        def rotate(q, stream):
            return mx.fast.rope(
                q, 128, traditional=False, base=1e6, scale=1.0, offset=16,
                stream=stream,
            )

        with mx.stream(mx.cpu):
            q = samples((1, 1, 32, 128)).transpose(0, 2, 1, 3)
            k = samples((1, 4, 256, 128))[:, :, 2:19]
            v = samples((1, 4, 256, 128))[:, :, 1:35:2]
            rotated_ref = rotate(q.astype(mx.float32), mx.cpu).astype(mx.bfloat16)
            out_ref = mx.fast.scaled_dot_product_attention(
                rotated_ref.astype(mx.float32),
                k.astype(mx.float32),
                v.astype(mx.float32),
                scale=128**-0.5, mask="causal",
            )

        rotated = rotate(q, mx.gpu)
        out = mx.fast.scaled_dot_product_attention(
            rotated, k, v, scale=128**-0.5, mask="causal",
            force_fused=True, stream=mx.gpu,
        )
        self.assertEqual(out.dtype, mx.bfloat16)
        for result, reference in ((rotated, rotated_ref), (out, out_ref)):
            np.testing.assert_allclose(
                result.tolist(), reference.tolist(), atol=1e-4, rtol=0.008
            )


if __name__ == "__main__":
    unittest.main()
