"""Tests for PTX regeneration that do not require a CUDA toolkit."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import generate


class GeneratorTests(unittest.TestCase):
    def test_portable_images(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch.object(generate, "compile_numerical") as compile_numerical:
                generate.generate(("vector", "reduction"), "missing-nvcc", directory)
                compile_numerical.assert_not_called()
            for name in ("vector.ptx", "reduction.ptx", "reduction_warp.ptx"):
                self.assertEqual((generate.KERNEL_DIR / name).read_bytes(),
                                 (directory / name).read_bytes())
            self.assertFalse((directory / "numerical.ptx").exists())

    def test_incompatible_numerical_image_preserves_existing_outputs(self):
        def incompatible_compiler(_nvcc, _directory, output):
            output.write_text(".version 8.7\n.target sm_50\n.address_size 64\n")

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            vector = directory / "vector.ptx"
            numerical = directory / "numerical.ptx"
            vector.write_bytes(b"old vector")
            numerical.write_bytes(b"old numerical")
            with patch.object(generate, "compile_numerical", incompatible_compiler):
                with self.assertRaisesRegex(ValueError, "expected .version 8.8"):
                    generate.generate(("vector", "numerical"), "nvcc", directory)

            self.assertEqual(vector.read_bytes(), b"old vector")
            self.assertEqual(numerical.read_bytes(), b"old numerical")
            self.assertEqual(sorted(p.name for p in directory.iterdir()),
                             ["numerical.ptx", "vector.ptx"])


if __name__ == "__main__":
    unittest.main()
