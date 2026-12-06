import unittest

import mlx.core as mx


@unittest.skipUnless(mx.is_available(mx.gpu), "requires a GPU")
class TestGPUAdd(unittest.TestCase):
    def test_contiguous_float32(self):
        for length in (0, 1, 17, 257, 4097):
            with self.subTest(length=length):
                a = mx.array(list(range(length)), dtype=mx.float32)
                b = mx.array([3.5] * length, dtype=mx.float32)
                result = mx.add(a, b, stream=mx.gpu)
                mx.eval(result)
                self.assertEqual(result.tolist(), [i + 3.5 for i in range(length)])

    def test_cpu_gpu_cpu_with_offset(self):
        with mx.stream(mx.cpu):
            base = mx.array([1.0, 2.0, 4.0, 8.0, 16.0])
            view = mx.add(base, base)[1:4]
        delta = mx.array([0.5, 1.5, 2.5])
        total = mx.add(view, delta, stream=mx.gpu)
        result = mx.multiply(total, delta, stream=mx.cpu)
        self.assertEqual(result.tolist(), [2.25, 14.25, 46.25])

    def test_dependency_across_gpu_streams(self):
        first = mx.new_stream(mx.gpu)
        second = mx.new_stream(mx.gpu)
        x = mx.array([1.0, 2.0, 3.0])
        y = mx.add(x, x, stream=first)
        mx.async_eval(y)
        z = mx.add(y, x, stream=second)
        del y
        self.assertEqual(z.tolist(), [3.0, 6.0, 9.0])

    def test_add_on_gpu_view(self):
        with mx.stream(mx.gpu):
            x = mx.array([1.0, 2.0, 3.0, 4.0, 5.0])[1:].reshape(2, 2)
            result = x + x
        self.assertEqual(result.tolist(), [[4.0, 6.0], [8.0, 10.0]])


if __name__ == "__main__":
    unittest.main()
