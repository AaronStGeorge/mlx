import unittest

import mlx.core as mx


@unittest.skipUnless(
    mx.is_available(mx.gpu) and mx.device_info().get("architecture") == "gfx1151",
    "requires the gfx1151 backend",
)
class TestHRXQuantized(unittest.TestCase):
    def test_selected_experts(self):
        with mx.stream(mx.cpu):
            words = mx.arange(4 * 3 * 16, dtype=mx.uint32).reshape(4, 3, 16)
            weights = words * 0x7654321 + 0x01234567
            scales = mx.arange(24, dtype=mx.bfloat16).reshape(4, 3, 2) / 8 + 1
            biases = mx.full((4, 3, 2), -1.5, dtype=mx.bfloat16)
            x = mx.arange(128, dtype=mx.bfloat16).reshape(1, 1, 128) % 7
            indices = mx.array([3, 1], dtype=mx.uint32)
            mx.eval(weights, scales, biases, x, indices)

        out = mx.gather_qmm(
            x, weights, scales, biases,
            rhs_indices=indices, transpose=True, group_size=64, bits=4,
            stream=mx.gpu,
        )
        expected = mx.gather_qmm(
            x, weights, scales, biases,
            rhs_indices=indices, transpose=True, group_size=64, bits=4,
            stream=mx.cpu,
        )
        self.assertEqual(out.tolist(), expected.tolist())

    def test_native_router(self):
        with mx.stream(mx.cpu):
            logits = ((mx.arange(128) * 43) % 128).astype(mx.bfloat16) / 32
            expected = mx.softmax(logits, precise=True)
            best = sorted(range(128), key=expected.tolist().__getitem__)[-8:]
            mx.eval(logits, expected)
        with mx.stream(mx.gpu):
            scores = mx.softmax(logits, precise=True)
            indices = mx.argpartition(scores, kth=-8)[-8:]
            selected = mx.take_along_axis(scores, indices, axis=-1)
        self.assertEqual(set(indices.tolist()), set(best))
        for index, probability in zip(indices.tolist(), selected.tolist()):
            self.assertAlmostEqual(probability, expected.tolist()[index], delta=0.00025)


if __name__ == "__main__":
    unittest.main()
