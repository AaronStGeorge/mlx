import unittest

import mlx.core as mx
import numpy as np


def bf16_values(x):
    values = np.asarray(x, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def read_bf16(x):
    return np.array(x.astype(mx.float32))


@unittest.skipUnless(
    mx.is_available(mx.gpu) and mx.device_info(mx.gpu).get("architecture") == "gfx1151",
    "requires the gfx1151 HRX backend",
)
class TestHRXQwenRouting(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.gpu))

    def test_fp32_router_matvec_from_offset_views(self):
        width, experts = 131, 5
        activations = np.ones((1, width), dtype=np.float32)
        weights = np.arange(width * experts, dtype=np.float32).reshape(experts, width)
        a = mx.array(np.r_[np.float32(-1), activations.ravel()])[1:].reshape(1, width)
        w = mx.array(np.r_[np.float32(-1), weights.ravel()])[1:].reshape(experts, width)
        np.testing.assert_array_equal(np.array(a @ w.T), activations @ weights.T)

    def test_precise_bf16_softmax_topk_and_weighted_sum(self):
        data = np.linspace(-2, 2, 128, dtype=np.float32)
        data = bf16_values(np.stack([data, data[::-1]]))
        gpu = mx.array(data).astype(mx.bfloat16)
        probabilities = mx.softmax(gpu, axis=-1, precise=True)
        experts = mx.argpartition(probabilities, kth=-8, axis=-1)[..., -8:]
        np.testing.assert_array_equal(
            np.array(experts), np.argsort(data, axis=-1)[..., -8:]
        )
        # The slice of expert indices preserves the partition's full row stride.
        selected = mx.take_along_axis(probabilities, experts, axis=-1)
        normalized = selected / mx.sum(selected, axis=-1, keepdims=True)
        values = np.arange(2 * 8 * 5, dtype=np.float32).reshape(2, 8, 5) / 16
        weighted = mx.sum(
            mx.array(values).astype(mx.bfloat16) * normalized[..., None], axis=-2
        )

        probabilities_ref = np.exp(data - data.max(axis=-1, keepdims=True))
        probabilities_ref /= probabilities_ref.sum(axis=-1, keepdims=True)
        probabilities_ref = bf16_values(probabilities_ref)
        np.testing.assert_allclose(
            read_bf16(probabilities), probabilities_ref, rtol=0.008, atol=0
        )
        selected_ref = np.take_along_axis(
            read_bf16(probabilities), np.array(experts), -1
        )
        np.testing.assert_array_equal(read_bf16(selected), selected_ref)
        normalized_ref = bf16_values(
            selected_ref / bf16_values(selected_ref.sum(axis=-1, keepdims=True))
        )
        np.testing.assert_array_equal(read_bf16(normalized), normalized_ref)
        expected = bf16_values(bf16_values(values * normalized_ref[..., None]).sum(-2))
        np.testing.assert_array_equal(read_bf16(weighted), expected)

    def test_stable_argsort_and_inverse_expert_permutation(self):
        rng = np.random.default_rng(7)
        for length in (0, 1, 127, 256, 257, 513, 16384):
            with self.subTest(length=length):
                keys = rng.integers(0, 128, length, dtype=np.uint32)
                keys[::5] = np.iinfo(np.uint32).max
                ids = mx.array(keys)
                order = mx.argsort(ids)
                inverse = mx.argsort(order)
                expected = np.argsort(keys, kind="stable")
                self.assertEqual(order.dtype, mx.uint32)
                np.testing.assert_array_equal(np.array(order), expected)
                np.testing.assert_array_equal(np.array(inverse), np.argsort(expected))
                np.testing.assert_array_equal(np.array(order // 8), expected // 8)

    def test_unsigned_floor_division(self):
        numerators = mx.array([0, 7, 2**32 - 1, 9], mx.uint32)
        divisors = mx.array([0, 3, 2, 0], mx.uint32)
        expected = [0, 2, 2**31 - 1, 0]
        np.testing.assert_array_equal(np.array(numerators // divisors), expected)

    def test_argsort_strided_axis_and_ties(self):
        rng = np.random.default_rng(19)
        for dtype in (mx.int32, mx.float32, mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                values = rng.integers(-16, 17, (3, 521, 2)).astype(np.float32)
                if dtype != mx.int32:
                    values[:, ::23, :] = np.nan
                    values[:, ::29, :] = -0.0
                    values[:, ::31, :] = np.inf
                    values[:, ::37, :] = -np.inf
                x = mx.array(values).astype(dtype)[:, -2:0:-1, :]
                expected = np.argsort(values[:, -2:0:-1, :], axis=1, kind="stable")
                np.testing.assert_array_equal(np.array(mx.argsort(x, axis=1)), expected)

    def test_paired_expert_projections_preserve_both_outputs(self):
        rng = np.random.default_rng(306)
        experts, columns, width = 5, 12, 2048
        x = mx.array(rng.normal(size=(1, 1, width)), dtype=mx.bfloat16)
        rhs = mx.array([2, 0, 2, 4, 1], mx.uint32)
        lhs = [mx.array(0, mx.uint32), mx.array(np.zeros(5, np.uint32))]
        banks = []
        for _ in range(2):
            packed = rng.integers(
                0, 2**32, (experts, columns, width // 8), dtype=np.uint32
            )
            shape = (experts, columns, width // 64)
            banks.append(
                (
                    mx.array(packed),
                    mx.array(rng.normal(size=shape), dtype=mx.bfloat16),
                    mx.array(rng.normal(size=shape), dtype=mx.bfloat16),
                )
            )
        mx.eval(x, rhs, *lhs, *banks[0], *banks[1])

        def project(i, indices=rhs, stream=None):
            return mx.gather_qmm(
                x, *banks[i], lhs_indices=lhs[i], rhs_indices=indices, stream=stream
            )

        # Separate eval calls give an independent single-projection result.
        expected = [read_bf16(project(i)) for i in range(2)]
        gate, up = project(0), project(1)
        other = mx.new_stream(mx.gpu)
        mx.async_eval(gate, up)
        combined = mx.add(gate, up, stream=other)
        np.testing.assert_array_equal(
            read_bf16(combined), bf16_values(expected[0] + expected[1])
        )
        for value, reference in zip((gate, up), expected):
            np.testing.assert_array_equal(read_bf16(value), reference)

        # Both projections also remain observable across fences within one tape.
        gate, up = project(0), project(1)
        gate_copy = mx.add(gate, mx.array(0, mx.bfloat16), stream=other)
        mx.async_eval(gate_copy, up)
        np.testing.assert_array_equal(read_bf16(gate_copy), expected[0])
        np.testing.assert_array_equal(read_bf16(up), expected[1])

        # The same activations can be routed to different experts or streams.
        reverse = mx.array([1, 4, 2, 0, 2], mx.uint32)
        expected_up = read_bf16(project(1, reverse))
        for second, reference in (
            (project(1, reverse), expected_up),
            (project(1, stream=other), expected[1]),
        ):
            gate = project(0)
            mx.eval(gate, second)
            np.testing.assert_array_equal(read_bf16(gate), expected[0])
            np.testing.assert_array_equal(read_bf16(second), reference)

    def test_bf16_affine_matvec_and_expert_gather(self):
        rng = np.random.default_rng(2026)
        for inner in (768, 2048, 4096):
            with self.subTest(inner=inner):
                levels = rng.integers(0, 16, (3, 8, inner), dtype=np.uint32)
                packed = np.sum(
                    levels.reshape(3, 8, -1, 8) << np.arange(0, 32, 4, dtype=np.uint32),
                    axis=-1,
                    dtype=np.uint32,
                )
                scales = np.full((3, 8, inner // 64), 1 / 128, dtype=np.float32)
                biases = np.full_like(scales, -1 / 32)
                weights = levels.astype(np.float32) / 128 - 1 / 32
                data = rng.integers(-4, 5, (2, 1, inner)).astype(np.float32) / 128
                p = mx.array(packed)
                s, b, x = (
                    mx.array(v).astype(mx.bfloat16) for v in (scales, biases, data)
                )

                projected = mx.quantized_matmul(x[0], p[0], s[0], b[0])
                self.assertEqual(projected.dtype, mx.bfloat16)
                np.testing.assert_array_equal(
                    read_bf16(projected), bf16_values(data[0] @ weights[0].T)
                )

                lhs, rhs = [1, 0, 1], [2, 1, 0]
                gathered = mx.gather_qmm(
                    x,
                    p,
                    s,
                    b,
                    lhs_indices=mx.array(lhs, mx.uint32),
                    rhs_indices=mx.array(rhs, mx.uint32),
                )
                expected = bf16_values(data[lhs] @ weights[rhs].swapaxes(-1, -2))
                np.testing.assert_array_equal(read_bf16(gathered), expected)


if __name__ == "__main__":
    unittest.main()
