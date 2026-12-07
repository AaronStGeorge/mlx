import unittest

import mlx.core as mx
import numpy as np


@unittest.skipUnless(
    mx.is_available(mx.gpu) and mx.device_info(mx.gpu).get("architecture") == "gfx1151",
    "requires the gfx1151 HRX backend",
)
class TestHRXLlamaKernels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)
        self.enterContext(mx.stream(mx.gpu))

    def test_packed_matmul_and_gather(self):
        for inner in (4096, 14336):
            with self.subTest(inner=inner):
                codes = self.rng.integers(0, 16, (8, inner), dtype=np.uint32)
                packed = np.sum(
                    codes.reshape(8, -1, 8) << np.arange(0, 32, 4, dtype=np.uint32),
                    axis=-1,
                    dtype=np.uint32,
                )
                scales = self.rng.uniform(0.02, 0.04, (8, inner // 64)).astype(
                    np.float16
                )
                biases = self.rng.uniform(-0.4, -0.2, scales.shape).astype(np.float16)
                weights = codes.astype(np.float32) * scales.astype(np.float32).repeat(
                    64, axis=-1
                ) + biases.astype(np.float32).repeat(64, axis=-1)
                args = tuple(mx.array(a) for a in (packed, scales, biases))
                data = self.rng.normal(0, inner**-0.5, (4, inner)).astype(np.float16)

                # Single-token dispatch chooses the K-specialized root.
                result = mx.quantized_matmul(mx.array(data[:1]), *args)
                self.assertEqual(result.dtype, mx.float16)
                expected = data[:1].astype(np.float32) @ weights.T
                np.testing.assert_allclose(np.array(result), expected, atol=0.001)

                # A reversed view still addresses the same packed weight columns.
                result = mx.quantized_matmul(mx.array(data)[:, ::-1], *args)
                expected = data[:, ::-1].astype(np.float32) @ weights.T
                np.testing.assert_allclose(np.array(result), expected, atol=0.001)

                result = mx.quantized_matmul(mx.array(data), *args)
                expected = data.astype(np.float32) @ weights.T
                np.testing.assert_allclose(np.array(result), expected, atol=0.001)

                if inner == 4096:
                    batch = [np.stack([a, a[::-1]]) for a in (packed, scales, biases)]
                    result = mx.gather_qmm(
                        mx.array(data.reshape(2, 2, inner)),
                        *(mx.array(a) for a in batch),
                        lhs_indices=mx.array([1, 0], mx.uint32),
                        rhs_indices=mx.array([0, 1], mx.uint32),
                    )
                    expected = np.stack(
                        [
                            data[2:].astype(np.float32) @ weights.T,
                            data[:2].astype(np.float32) @ weights[::-1].T,
                        ]
                    )
                    np.testing.assert_allclose(np.array(result), expected, atol=0.001)

    def test_embedding_and_affine_quantize(self):
        packed = np.full((4, 8), 0x33333333, dtype=np.uint32)
        scale = np.array([[1.0009765625], [0.125], [-0.25], [0.5]], dtype=np.float16)
        bias = -scale
        indices = mx.array([-1, 2, 0], mx.int32)[::-1]
        rows = [mx.take(mx.array(a), indices, axis=0) for a in (packed, scale, bias)]
        np.testing.assert_array_equal(np.array(rows[0]), packed[[0, 2, 3]])
        np.testing.assert_array_equal(np.array(rows[1]), scale[[0, 2, 3]])
        np.testing.assert_array_equal(np.array(rows[2]), bias[[0, 2, 3]])
        expected = (np.float16(3) * scale + bias)[[0, 2, 3]].repeat(64, axis=-1)
        np.testing.assert_array_equal(np.array(mx.dequantize(*rows)), expected)

        original = np.tile(np.arange(-8, 8, dtype=np.float16), (2, 4))
        words, scales, biases = mx.quantize(mx.array(original))
        codes = (original + np.float16(8)).astype(np.uint32).reshape(2, 8, 8)
        expected_words = np.sum(
            codes << np.arange(0, 32, 4, dtype=np.uint32), axis=-1, dtype=np.uint32
        )
        np.testing.assert_array_equal(np.array(words), expected_words)
        np.testing.assert_array_equal(np.array(scales), [[1], [1]])
        np.testing.assert_array_equal(np.array(biases), [[-8], [-8]])
        np.testing.assert_array_equal(
            np.array(mx.dequantize(words, scales, biases)), original
        )

    def test_rope_norm_and_sigmoid(self):
        values = self.rng.normal(size=(1, 4, 3, 128)).astype(np.float16)
        weight = self.rng.uniform(0.5, 1.5, 128).astype(np.float16)
        x = mx.array(values.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
        v32 = values.astype(np.float32)
        normalized = v32 / np.sqrt(np.mean(v32**2, axis=-1, keepdims=True) + 1e-5)
        expected = normalized.astype(np.float16) * weight
        result = mx.fast.rms_norm(x, mx.array(weight), 1e-5)
        np.testing.assert_allclose(np.array(result), expected, atol=0.002, rtol=0.001)
        sigmoid = (1 / (1 + np.exp(-v32))).astype(np.float16)
        np.testing.assert_array_max_ulp(np.array(mx.sigmoid(x)), sigmoid, maxulp=1)

        freqs = np.geomspace(1, 500000, 32).astype(np.float32)
        for offset in (259, 10_000_003):
            with self.subTest(offset=offset):
                theta = (np.arange(3, dtype=np.float32)[:, None] + offset) * (
                    np.float32(1.0) / freqs
                )
                sin, cos = np.sin(theta), np.cos(theta)
                a, b = v32[..., :32], v32[..., 32:64]
                expected = np.concatenate(
                    [a * cos - b * sin, a * sin + b * cos, v32[..., 64:]], axis=-1
                ).astype(np.float16)
                result = mx.fast.rope(
                    x,
                    64,
                    traditional=False,
                    base=None,
                    scale=1.0,
                    offset=offset,
                    freqs=mx.array(freqs),
                )
                np.testing.assert_allclose(
                    np.array(result), expected, atol=0.002, rtol=0.001
                )
                np.testing.assert_array_equal(
                    np.array(result)[..., 64:], values[..., 64:]
                )

    def test_cache_growth_and_causal_attention(self):
        initial = self.rng.normal(size=(1, 2, 255, 128)).astype(np.float16)
        updates = self.rng.normal(size=(1, 2, 4, 128)).astype(np.float16)
        cache = mx.zeros((1, 2, 256, 128), mx.float16)
        cache[..., :255, :] = mx.array(initial)
        past = cache[..., :255, :]
        mx.eval(past)

        grown = mx.concatenate([past, mx.zeros_like(cache)], axis=2)
        # A reversed update has a negative stride and aliases no cache storage.
        grown[..., 255:259, :] = mx.array(updates)[..., ::-1, :]
        prefix = grown[..., :259, :]
        expected_prefix = np.concatenate([initial, updates[..., ::-1, :]], axis=2)
        np.testing.assert_array_equal(np.array(prefix), expected_prefix)
        np.testing.assert_array_equal(np.array(grown[..., 259:, :]), 0)

        cache[..., 1:5, :] = mx.array(updates)
        mx.eval(cache)
        np.testing.assert_array_equal(np.array(past), initial)

        history = expected_prefix.astype(np.float32).repeat(4, axis=1)
        scale = 128**-0.5
        for queries, mask in ((4, "causal"), (1, None)):
            with self.subTest(queries=queries, mask=mask):
                q = self.rng.normal(size=(1, queries, 8, 128)).astype(np.float16)
                q_gpu = mx.array(q).transpose(0, 2, 1, 3)
                q_ref = q.transpose(0, 2, 1, 3).astype(np.float32)
                scores = q_ref @ history.swapaxes(-1, -2) * scale
                if mask is not None:
                    last = 259 - queries + np.arange(queries)
                    scores = np.where(np.arange(259) <= last[:, None], scores, -np.inf)
                weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
                weights /= weights.sum(axis=-1, keepdims=True)
                expected = weights @ history
                result = mx.fast.scaled_dot_product_attention(
                    q_gpu, prefix, prefix, scale=scale, mask=mask, force_fused=True
                )
                np.testing.assert_allclose(
                    np.array(result), expected, atol=0.002, rtol=0.001
                )


if __name__ == "__main__":
    unittest.main()
