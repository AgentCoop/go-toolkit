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

        self.assertEqual(catalog["version"], 2)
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


        owners = {}
        owned_sources = set(catalog["source_owners"])
        support = catalog["support_sources"]
        composition = catalog["composition_sources"]
        declared_sources = list(owned_sources) + support + composition
        self.assertEqual(len(declared_sources), len(set(declared_sources)))
        actual_sources = {
            p.relative_to(generate.SOURCE_DIR).as_posix()
            for p in generate.SOURCE_DIR.rglob("*")
            if p.is_file() and p.suffix in (".py", ".cu", ".cuh")
            and p.name != "__init__.py"
            and "__pycache__" not in p.parts
        }
        self.assertEqual(set(declared_sources), actual_sources)

        # Domains are a filesystem organization; the taxonomy above remains
        # an independent mathematical classification.
        implemented = set()
        for source, symbols in catalog["source_owners"].items():
            parts = Path(source).parts
            self.assertGreaterEqual(len(parts), 2)
            self.assertNotEqual(parts[0], "shared")
            self.assertTrue(symbols, source)
            domain = "/".join(parts[:2]) if parts[0] == "blas" else parts[0]
            if parts[0] == "blas":
                self.assertIn(parts[1], ("level1", "level2", "level3"))
            implemented.add(domain)
            for symbol in symbols:
                self.assertNotIn(symbol, owners, f"duplicate owner: {symbol}")
                owners[symbol] = source
        self.assertEqual(set(symbol_categories), set(owners))
        actual_domains = {
            p.name for p in generate.SOURCE_DIR.iterdir()
            if p.is_dir() and not p.name.startswith("_")
            and p.name not in ("shared", "blas")
        }
        actual_domains.update(
            f"blas/{p.name}" for p in (generate.SOURCE_DIR / "blas").iterdir()
            if p.is_dir() and not p.name.startswith("_")
        )
        self.assertEqual(implemented, actual_domains)

        # The composition units report actual emitter provenance. Check it
        # independently for both portable and warp variants.
        for module, entries in (
            ("vector.ptx", generate.vector_module.source_entries()),
            ("reduction.ptx", generate.reduction_module.source_entries()),
            ("reduction_warp.ptx", generate.reduction_module.source_entries(True)),
        ):
            actual_owners = {}
            for emitter, body in entries:
                path = Path(emitter.__file__).resolve().relative_to(generate.SOURCE_DIR).as_posix()
                for symbol in re.findall(r"(?m)^\s*(?:\.\w+\s+)*\.entry\s+([A-Za-z_$][\w$]*)", body):
                    self.assertNotIn(symbol, actual_owners)
                    actual_owners[symbol] = path
            expected = {symbol: owners[symbol] for group in modules[module].values()
                        for symbol in group}
            self.assertEqual(actual_owners, expected, module)

        # CUDA C++ owner headers are included directly in the thin numerical
        # composition unit; support headers may not own independent entries.
        includes = set(re.findall(r'^#include "([^"]+)"',
                                  (generate.SOURCE_DIR / "numerical.cu").read_text(),
                                  re.MULTILINE))
        numerical = {symbol for group in modules["numerical.ptx"].values()
                     for symbol in group}
        self.assertEqual({owners[symbol] for symbol in numerical},
                         {p for p in owned_sources if p.endswith(".cuh")})
        self.assertTrue({owners[symbol] for symbol in numerical} <= includes)


if __name__ == "__main__":
    unittest.main()
