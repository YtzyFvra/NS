"""Manifest validation: missing fields, unknown version, weights length mismatch."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ns import __version__
from ns.check import check_package
from ns.package import (
    REQUIRED_MANIFEST_FIELDS,
    ManifestError,
    expected_weight_bytes,
    load_package,
    new_manifest_skeleton,
    save_package,
)
from ns.proxy import INPUT_DEFS, OUTPUT_DEFS
from ns.train import NUM_FREQUENCIES, train_proxy

_CACHE: dict = {}


def _trained():
    if "model" not in _CACHE:
        _CACHE["model"], _CACHE["vectors"] = train_proxy(steps=300, batch=32, lr=0.08, seed=2)
    return _CACHE["model"], _CACHE["vectors"]


def _manifest(model, vectors) -> dict:
    doc = new_manifest_skeleton("ns-train-proxy", __version__)
    doc["material_class"] = "pipeline_proxy_cheap_v1"
    doc["layer_sizes"] = list(model.spec.layer_sizes)
    doc["inputs"] = copy.deepcopy(INPUT_DEFS)
    doc["outputs"] = copy.deepcopy(OUTPUT_DEFS)
    doc["encoding"] = {
        "type": "frequency",
        "num_frequencies": NUM_FREQUENCIES,
        "raw_dim": 5,
        "encoded_dim": 30,
    }
    doc["activation"] = "relu"
    doc["output_postprocess"] = {"type": "none"}
    doc["reference_function"] = "pipeline_proxy_cheap_v1"
    doc["test_vectors"] = copy.deepcopy(vectors)
    return doc


class ManifestValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name) / "pkg"
        model, vectors = _trained()
        save_package(self.root, _manifest(model, vectors), model)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _read(self) -> dict:
        return json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

    def _write(self, doc: dict) -> None:
        (self.root / "manifest.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    def _assert_fails(self, needle: str) -> None:
        passed, failed, messages = check_package(self.root)
        text = "\n".join(messages)
        self.assertGreater(failed, 0, msg=text)
        self.assertIn(needle, text)
        proc = subprocess.run(
            [sys.executable, "-m", "ns.check", str(self.root)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_valid_package_passes(self) -> None:
        doc, weights = load_package(self.root)
        self.assertEqual(doc["kind"], "ns")
        self.assertEqual(weights.spec.layer_sizes, doc["layer_sizes"])
        passed, failed, messages = check_package(self.root)
        self.assertEqual(failed, 0, msg="\n".join(messages))
        self.assertGreaterEqual(passed, 8)

    def test_required_field_list(self) -> None:
        self.assertEqual(
            set(REQUIRED_MANIFEST_FIELDS),
            {
                "format_version",
                "kind",
                "layer_sizes",
                "weight_layout",
                "dtype",
                "inputs",
                "outputs",
                "encoding",
                "activation",
                "output_postprocess",
                "test_vectors",
            },
        )

    def test_each_missing_required_field_fails(self) -> None:
        original = self._read()
        for field in REQUIRED_MANIFEST_FIELDS:
            with self.subTest(field=field):
                doc = copy.deepcopy(original)
                del doc[field]
                self._write(doc)
                self._assert_fails("missing required field")
                self._assert_fails(field)
        self._write(original)

    def test_unknown_format_version_fails(self) -> None:
        for bad in (2, 0, 99, "1"):
            with self.subTest(version=bad):
                doc = self._read()
                doc["format_version"] = bad
                self._write(doc)
                self._assert_fails("unsupported format_version")

    def test_weights_shorter_than_layer_sizes_fails(self) -> None:
        wf = self.root / "weights.bin"
        blob = wf.read_bytes()
        wf.write_bytes(blob[:-4])
        self._assert_fails("weights length mismatch")

    def test_weights_longer_than_layer_sizes_fails(self) -> None:
        wf = self.root / "weights.bin"
        wf.write_bytes(wf.read_bytes() + b"\x00\x00\x00\x00")
        self._assert_fails("weights length mismatch")

    def test_layer_sizes_changed_without_weights_fails(self) -> None:
        doc = self._read()
        doc["layer_sizes"] = [30, 16, 32, 32, 4]
        self._write(doc)
        self._assert_fails("weights length mismatch")

    def test_expected_weight_bytes(self) -> None:
        sizes = [30, 32, 32, 32, 4]
        count = (32 * 30 + 32) + (32 * 32 + 32) + (32 * 32 + 32) + (4 * 32 + 4)
        self.assertEqual(expected_weight_bytes(sizes), 4 * count)
        self.assertEqual((self.root / "weights.bin").stat().st_size, 4 * count)

    def test_bad_field_values_fail(self) -> None:
        cases = [
            ("kind", "ntc", "kind"),
            ("weight_layout", "column_major", "weight_layout"),
            ("dtype", "float16", "dtype"),
            ("activation", "tanh", "activation"),
            ("output_postprocess", {"type": "sigmoid"}, "output_postprocess"),
            ("test_vectors", [], "test_vectors"),
            ("layer_sizes", [30, 32, 32, 4], "weights length mismatch"),
        ]
        original = self._read()
        for key, value, needle in cases:
            with self.subTest(key=key):
                doc = copy.deepcopy(original)
                doc[key] = value
                self._write(doc)
                self._assert_fails(needle)
        self._write(original)

    def test_missing_weights_file_fails(self) -> None:
        (self.root / "weights.bin").unlink()
        self._assert_fails("weights file not found")

    def test_load_raises_manifest_error(self) -> None:
        doc = self._read()
        del doc["dtype"]
        self._write(doc)
        with self.assertRaises(ManifestError):
            load_package(self.root)


if __name__ == "__main__":
    unittest.main()
