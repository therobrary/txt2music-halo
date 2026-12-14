"""Synthetic contract tests for the ACE Max-Speed exporter."""

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("export_ace_ms.py")
spec = importlib.util.spec_from_file_location("export_ace_ms", SCRIPT)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class MaxSpeedExportTest(unittest.TestCase):
    def test_pack_unpack_and_dequantization(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        values = torch.arange(2 * 3 * 32, dtype=torch.uint8).reshape(2, 3, 32) % 16
        packed = exporter._pack_u4(values)
        self.assertEqual(tuple(packed.shape), (2, 48))
        self.assertTrue(torch.equal(exporter._unpack_u4(packed, 3), values))

        weight = torch.linspace(-2.5, 3.5, 96).reshape(1, 96)
        packed, scales, mins = exporter._asymmetric_u4(weight)
        restored_q = exporter._unpack_u4(packed, 3)
        restored = restored_q.float() * scales.float()[..., None] + mins.float()[..., None]
        self.assertEqual(tuple(scales.shape), (1, 3))
        self.assertEqual(tuple(mins.shape), (1, 3))
        self.assertLessEqual((restored - weight.reshape(1, 3, 32)).abs().max().item(), 0.25)

    def test_manifest_profile_fields(self):
        self.assertEqual(exporter.PROFILE_MANIFEST, {
            "profile": "ace-ms",
            "lm_quantization": "asymmetric_u4_g32",
            "dit_default_steps": 8,
        })
        self.assertEqual(exporter.GROUP_SIZE, 32)

    def test_requires_group_aligned_matrix(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        with self.assertRaisesRegex(ValueError, "divisible"):
            exporter._asymmetric_u4(torch.zeros((2, 31)))


if __name__ == "__main__":
    unittest.main()
