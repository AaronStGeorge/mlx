import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np


def check_qmv_cache():
    log = Path(os.environ["QMV_COMPILE_LOG"])
    initial_count = len(log.read_text().splitlines())
    for call, (width, expected_count) in enumerate(
        [(4096, 1), (4096, 1), (14336, 2), (4096, 2)], start=1
    ):
        x = mx.array(np.full((1, width), call / 8, np.float16))
        weights = mx.array(np.zeros((4, width // 8), np.uint32))
        scales = mx.array(np.ones((4, width // 64), np.float16))
        biases = mx.array(np.ones((4, width // 64), np.float16))
        y = mx.quantized_matmul(
            x, weights, scales, biases, transpose=True, group_size=64, bits=4
        )
        np.testing.assert_array_equal(np.asarray(y), np.full((1, 4), call * width / 8))
        assert len(log.read_text().splitlines()) - initial_count == expected_count

    # Two live routed outputs should compile one paired export, reused on new calls.
    x = mx.array(np.ones((1, 1, 2048), np.float32), mx.bfloat16)
    w = mx.array(np.zeros((2, 4, 256), np.uint32))
    s = mx.array(np.ones((2, 4, 32), np.float32), mx.bfloat16)
    rhs = mx.array([1, 0], mx.uint32)
    lhs = mx.array([0, 0], mx.uint32)
    biases = (s, mx.add(s, s))
    mx.eval(x, w, s, rhs, lhs, *biases)
    start = len(log.read_text().splitlines())
    for _ in range(2):
        outputs = [
            mx.gather_qmm(x, w, s, b, lhs_indices=lhs, rhs_indices=rhs)
            for b in biases
        ]
        mx.eval(*outputs)
        for i, out in enumerate(outputs, start=1):
            np.testing.assert_array_equal(np.asarray(out.astype(mx.float32)), 2048 * i)
        assert log.read_text().splitlines()[start:] == ["--root=qmv_affine4_bf16_pair"]


@unittest.skipUnless(
    mx.is_available(mx.gpu) and mx.device_info(mx.gpu).get("architecture") == "gfx1151",
    "requires the gfx1151 HRX backend",
)
class TestHRXJIT(unittest.TestCase):
    def test_qmv_compiles_once_per_width_per_process(self):
        compiler = shutil.which(os.environ.get("MLX_HRX_LOOM_COMPILE", "loom-compile"))
        if not compiler:
            self.skipTest("set MLX_HRX_LOOM_COMPILE or put loom-compile on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp, "calls")
            log.touch()
            wrapper = Path(tmp, "compiler")
            wrapper.write_text(
                "#!/bin/sh\n"
                "for arg do\n"
                '  case "$arg" in --root=qmv_affine4_*)\n'
                '    echo "$arg" >> "$QMV_COMPILE_LOG" ;;\n'
                "  esac\n"
                "done\n"
                'exec "$QMV_REAL_COMPILER" "$@"\n'
            )
            wrapper.chmod(0o700)
            env = dict(
                os.environ,
                MLX_HRX_LOOM_COMPILE=str(wrapper),
                QMV_REAL_COMPILER=compiler,
                QMV_COMPILE_LOG=str(log),
            )
            for _ in range(2):
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from test_hrx_jit import check_qmv_cache\ncheck_qmv_cache()",
                    ],
                    cwd=Path(__file__).parent,
                    env=env,
                    check=True,
                )

    def test_replayed_reduction_preserves_previous_outputs(self):
        self.enterContext(mx.stream(mx.gpu))
        rng = np.random.default_rng(5)
        for dtype in (mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                rows = []
                for i, size in enumerate((4096, 4096, 4095, 4095, 4096)):
                    values = rng.normal(size=size + 1).astype(np.float32)
                    values[-1] = 8 + i
                    rows.append(mx.array(values, dtype=dtype)[1:])
                with patch.dict(os.environ, MLX_HRX_GRAPH_REPLAY="0"):
                    expected = [mx.logsumexp(row).item() for row in rows]
                with patch.dict(os.environ, MLX_HRX_GRAPH_REPLAY="1"):
                    outputs = []
                    for row in rows:
                        result = mx.logsumexp(row)
                        mx.async_eval(result)
                        outputs.append(result)
                    self.assertEqual([result.item() for result in outputs], expected)
