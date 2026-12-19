"""Tests for PTX regeneration that do not require a CUDA toolkit."""
from pathlib import Path
import json
import re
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
                self.assertEqual((generate.MODULE_DIR / name).read_bytes(),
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


    def test_kernel_catalog_is_complete_and_exclusive(self):
        directory = generate.KERNEL_DIR
        def reject_duplicate_keys(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError(f"duplicate JSON key: {key}")
                obj[key] = value
            return obj

        catalog = json.loads((directory / "catalog.json").read_text(),
                             object_pairs_hook=reject_duplicate_keys)
        taxonomy_path = (directory / catalog["taxonomy"]).resolve()
        taxonomy = json.loads(taxonomy_path.read_text(),
                              object_pairs_hook=reject_duplicate_keys)
        # Keep the canonical machine-readable IDs synchronized with the
        # human reference. Every family has an explicit residual leaf.
        text = taxonomy_path.with_suffix(".md").read_text()
        section = text.split("## 3. Comprehensive family catalog", 1)[1].split("## 4.", 1)[0]
        documented = []
        for match in re.finditer(
            r"^### 3\.\d+ [^\n]+ — `([a-z_]+)`\n(.*?)(?=^### |\Z)",
            section,
            re.MULTILINE | re.DOTALL,
        ):
            family, content = match.groups()
            leaves = re.findall(r"^\| ([a-z_]+) \|", content, re.MULTILINE)
            if "other" not in leaves:
                leaves.append("other")
            documented.append({"id": family, "leaves": leaves})
        self.assertEqual(taxonomy["families"], documented)
        family_ids = [f["id"] for f in taxonomy["families"]]
        self.assertEqual(len(family_ids), len(set(family_ids)))
        valid = set()
        for family in taxonomy["families"]:
            leaves = family["leaves"]
            self.assertEqual(len(leaves), len(set(leaves)), family["id"])
            self.assertEqual(leaves[-1], "other", family["id"])
            valid.update(family["id"] + "." + leaf for leaf in leaves)

        modules = catalog["modules"]
        actual_modules = {p.name for p in generate.MODULE_DIR.glob("*.ptx")}
        self.assertEqual(set(modules), actual_modules)
        self.assertEqual(actual_modules, set(generate.TARGETS))

        # Only implemented semantic families have source directories.
        implemented = {leaf.split(".")[0] for categories in modules.values()
                       for leaf in categories}
        family_dirs = {p.name for p in generate.SOURCE_DIR.iterdir()
                       if p.is_dir() and not p.name.startswith("_")}
        self.assertEqual(family_dirs, implemented | {"shared"})
        self.assertFalse(list(directory.glob("*.ptx")))
        self.assertFalse(list(generate.SOURCE_DIR.rglob("*.ptx")))

        symbol_categories = {}
        for module, categories in modules.items():
            with self.subTest(module=module):
                actual = re.findall(
                    r"(?m)^\s*(?:\.\w+\s+)*\.entry\s+([A-Za-z_$][\w$]*)",
                    (generate.MODULE_DIR / module).read_text(),
                )
                self.assertEqual(len(actual), len(set(actual)), module)
                classified = {}
                for leaf, symbols in categories.items():
                    self.assertIn(leaf, valid)
                    self.assertTrue(symbols, leaf)
                    for symbol in symbols:
                        self.assertNotIn(symbol, classified, f"{module}: {symbol}")
                        classified[symbol] = leaf
                        previous = symbol_categories.setdefault(symbol, leaf)
                        self.assertEqual(previous, leaf, f"inconsistent variant: {symbol}")
                self.assertEqual(set(actual), set(classified))


if __name__ == "__main__":
    unittest.main()
