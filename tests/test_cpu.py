"""CPU tests for NS forward, train, package roundtrip, checker."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ns.check import check_package
from ns.forward import frequency_encode, matvec_row_major, encode_and_forward
from ns.package import load_package
from ns.proxy import pipeline_proxy_cheap_v1
from ns.train import train_proxy
from ns.package import new_manifest_skeleton, save_package
from ns import __version__
from ns.proxy import INPUT_DEFS, OUTPUT_DEFS
from ns.train import NUM_FREQUENCIES


class ForwardTests(unittest.TestCase):
    def test_matvec(self) -> None:
        # y = [[1,2],[3,4]] @ [1,1] + [0,1] = [3,8]
        w = [1.0, 2.0, 3.0, 4.0]
        y = matvec_row_major(w, 2, 2, [1.0, 1.0], [0.0, 1.0])
        self.assertEqual(y, [3.0, 8.0])

    def test_freq_dim(self) -> None:
        enc = frequency_encode([0.1, 0.2, 0.3, 0.4, 0.5], 3)
        self.assertEqual(len(enc), 30)

    def test_proxy_shape(self) -> None:
        y = pipeline_proxy_cheap_v1([0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertEqual(len(y), 4)


class TrainPackageTests(unittest.TestCase):
    def test_train_export_check(self) -> None:
        # Keep steps modest for CI/CPU time; still should pass its own test vectors.
        model, vectors = train_proxy(steps=800, batch=32, lr=0.08, seed=1)
        self.assertEqual(model.spec.layer_sizes[0], 30)
        self.assertEqual(model.spec.layer_sizes[-1], 4)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            doc = new_manifest_skeleton("ns-train-proxy", __version__)
            doc["material_class"] = "pipeline_proxy_cheap_v1"
            doc["layer_sizes"] = model.spec.layer_sizes
            doc["inputs"] = INPUT_DEFS
            doc["outputs"] = OUTPUT_DEFS
            doc["encoding"] = {
                "type": "frequency",
                "num_frequencies": NUM_FREQUENCIES,
                "raw_dim": 5,
                "encoded_dim": 30,
            }
            doc["activation"] = "relu"
            doc["reference_function"] = "pipeline_proxy_cheap_v1"
            doc["test_vectors"] = vectors
            save_package(root, doc, model)
            doc2, model2 = load_package(root)
            self.assertEqual(doc2["kind"], "ns")
            # Spot-check forward equality
            inp = vectors[0]["input"]
            a = encode_and_forward(inp, model, NUM_FREQUENCIES)
            b = encode_and_forward(inp, model2, NUM_FREQUENCIES)
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=5)
            passed, failed, messages = check_package(root)
            self.assertEqual(failed, 0, msg="\n".join(messages))
            self.assertGreaterEqual(passed, 8)


if __name__ == "__main__":
    unittest.main()
