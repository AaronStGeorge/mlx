import unittest
from functools import partial

import mlx.core as mx
import numpy as np


@unittest.skipUnless(
    mx.is_available(mx.gpu) and mx.device_info(mx.gpu).get("architecture") == "gfx1151",
    "requires the gfx1151 HRX backend",
)
class TestHRXElementwise(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.gpu))
        self.rng = np.random.default_rng(2026)

    def test_stock_swiglu(self):
        try:
            from mlx_lm.models.activations import swiglu
        except ModuleNotFoundError as error:
            if error.name != "mlx_lm":
                raise
            self.skipTest("requires mlx-lm")

        for length in (4, 1):
            with self.subTest(length=length):
                shape = (1, length, 14336)
                gate, up = (
                    mx.array(self.rng.normal(size=shape).astype(np.float16))
                    for _ in range(2)
                )
                actual = np.array(swiglu(gate, up))
                eager = np.array((gate * mx.sigmoid(gate)) * up)
                np.testing.assert_array_equal(
                    actual.view(np.uint16), eager.view(np.uint16)
                )

    def test_unsupported_compiled_node(self):
        f = mx.compile(lambda x: mx.sin(x) + x)
        x = mx.array(np.zeros((1, 5), dtype=np.float16))
        with self.assertRaisesRegex(RuntimeError, r"Sin.*float16.*\[1, 5\]"):
            mx.eval(f(x))

    def test_strided_inputs_and_multiple_outputs(self):
        @partial(mx.compile, shapeless=True)
        def f(x, y):
            summed = x + y
            return summed, summed * 2

        raw = self.rng.normal(size=(5, 6)).astype(np.float32)
        view = mx.array(raw)[1:4, ::-2]
        y = np.array([1, 3, 5], dtype=np.float32)
        a, b = f(view, mx.array(y))
        expected_view = raw[1:4, ::-2]
        expected = expected_view + y
        np.testing.assert_array_equal(np.array(a), expected)
        np.testing.assert_array_equal(np.array(b), 2 * expected)
        np.testing.assert_array_equal(np.array(mx.contiguous(view)), expected_view)
        np.testing.assert_array_equal(
            np.array(view.reshape(-1)), expected_view.reshape(-1)
        )
        np.testing.assert_array_equal(np.array(view.tolist()), expected_view)

    def test_rotary_frequency_initialization(self):
        try:
            from mlx_lm.models.rope_utils import Llama3RoPE
        except ModuleNotFoundError as error:
            if error.name != "mlx_lm":
                raise
            self.skipTest("requires mlx-lm")

        rope = Llama3RoPE(
            128,
            base=500000,
            scaling_config={
                "factor": 8,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        )
        np.testing.assert_array_equal(
            np.array(mx.arange(30, -10, -4)), np.arange(30, -10, -4)
        )
        freqs = np.float32(500000) ** (np.arange(0, 128, 2, dtype=np.float32) / 128)
        wavelens = np.float32(2 * np.pi) * freqs
        freqs = np.where(wavelens > 8192, freqs * 8, freqs)
        smooth = (8192 / wavelens - 1) / 3
        expected = np.where(
            (wavelens > 2048) & (wavelens < 8192),
            freqs / ((1 - smooth) / 8 + smooth),
            freqs,
        )
        np.testing.assert_allclose(np.array(rope._freqs), expected, rtol=5e-6)

    def test_greedy_selection(self):
        for dtype, rtol in ((np.float16, 5e-4), (np.float32, 3e-6)):
            with self.subTest(dtype=dtype):
                row = self.rng.normal(0.5, 5, (1, 128256)).astype(dtype)
                row[0, 1023] = row[0, 60005] = 30
                logits = mx.array(row)
                lse = mx.logsumexp(logits, keepdims=True)
                logprobs = logits - lse
                token = mx.argmax(logprobs, axis=-1)
                mx.async_eval(token, logprobs)
                self.assertEqual(token.item(), 1023)
                reference = np.logaddexp.reduce(
                    row.astype(np.float64), axis=-1, keepdims=True
                )
                np.testing.assert_allclose(np.array(lse), reference, rtol=rtol)
                np.testing.assert_allclose(
                    np.array(logprobs), row - reference.astype(dtype), rtol=1e-5
                )

    def test_sampling_nonfinite_values(self):
        for row, winner, lse in (
            ([-np.inf] * 1025, 0, -np.inf),
            ([0] * 1024 + [np.inf], 1024, np.inf),
            ([0] * 1024 + [np.nan, np.inf, np.nan], 1024, np.nan),
            ([-np.inf] * 1024 + [1], 1024, 1),
        ):
            x = mx.array(row, dtype=mx.float16)
            self.assertEqual(mx.argmax(x).item(), winner)
            np.testing.assert_allclose(mx.logsumexp(x).item(), lse, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
