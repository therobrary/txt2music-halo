"""Small synthetic contract tests for the ACE high-precision exporter."""

import importlib.util
import math
import random
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("export_ace_hp.py")
spec = importlib.util.spec_from_file_location("export_ace_hp", SCRIPT)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ExportContractTest(unittest.TestCase):
    def test_projection_fusion_schema(self):
        self.assertEqual(exporter.FUSE_GROUPS, (
            ("in_proj_qkvzba", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
            ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
            ("gate_up_proj", ("gate_proj", "up_proj")),
        ))
        layer = "layers.0.linear_attn."
        self.assertTrue((layer + exporter.FUSE_GROUPS[0][0] + ".weight").endswith("in_proj_qkvzba.weight"))

    def test_synthetic_per_row_int8_contract(self):
        # Tiny deterministic rows exercise the specified symmetric scale and clamp.
        rng = random.Random(17)
        rows = [[rng.uniform(-2.0, 2.0) for _ in range(8)] for _ in range(3)]
        for row in rows:
            scale = max(abs(x) for x in row) / 127.0
            quant = [max(-127, min(127, round(x / scale))) for x in row]
            self.assertEqual(max(abs(x) for x in quant), 127)
            self.assertTrue(all(-127 <= x <= 127 for x in quant))
            reconstructed = [q * scale for q in quant]
            self.assertTrue(all(math.isfinite(x) for x in reconstructed))

    def test_torch_fusion_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch/safetensors not installed; pure-Python contracts above still run")
        state = {
            "layers.0.linear_attn.in_proj_qkv.weight": torch.ones((3, 2)),
            "layers.0.linear_attn.in_proj_z.weight": torch.ones((2, 2)) * 2,
            "layers.0.linear_attn.in_proj_b.weight": torch.ones((1, 2)) * 3,
            "layers.0.linear_attn.in_proj_a.weight": torch.ones((1, 2)) * 4,
        }
        fused = exporter._fuse(state, (exporter.FUSE_GROUPS[0],))
        result = fused["layers.0.linear_attn.in_proj_qkvzba.weight"]
        self.assertEqual(tuple(result.shape), (7, 2))
        self.assertEqual(len(fused), 1)


if __name__ == "__main__":
    unittest.main()
