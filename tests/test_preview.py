"""Preview panes, batch validation, and CLI batch errors."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ns.preview_image import DISPLAY_MODES, GAP, SpherePreview, ppm_bytes, sphere_inputs
from ns.train import MAX_BATCH, BatchError, ProxyTrainer, train_proxy, validate_batch


class BatchTests(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(validate_batch(1), 1)
        self.assertEqual(validate_batch(64), 64)
        self.assertEqual(validate_batch(MAX_BATCH), MAX_BATCH)

    def test_invalid(self) -> None:
        for bad in (0, -5, MAX_BATCH + 1, 10**9):
            with self.assertRaises(BatchError):
                validate_batch(bad)
        with self.assertRaises(BatchError):
            validate_batch(2.5)  # type: ignore[arg-type]

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "ns", *args],
            cwd=ROOT, capture_output=True, text=True,
        )

    def test_cli_rejects_bad_batch(self) -> None:
        for bad in ("0", "-1", str(MAX_BATCH + 1)):
            res = self._run("--out-dir", str(ROOT / "tests" / "_out_bad_batch"), "--batch", bad)
            self.assertEqual(res.returncode, 2, msg=res.stderr)
            self.assertIn("--batch", res.stderr)
            self.assertIn("per step", res.stderr)
        self.assertFalse((ROOT / "tests" / "_out_bad_batch").exists())

    def test_cli_help_says_samples_per_step(self) -> None:
        res = self._run("--help")
        self.assertEqual(res.returncode, 0)
        text = " ".join(res.stdout.split())
        self.assertIn("samples per step", text)
        self.assertIn("does not use video memory", text)

    def test_cli_requires_out_dir_without_preview(self) -> None:
        res = self._run("--steps", "1")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--out-dir", res.stderr)


class TrainerTests(unittest.TestCase):
    def test_incremental_matches_train_proxy(self) -> None:
        model, _ = train_proxy(steps=40, batch=16, lr=0.05, seed=5)
        tr = ProxyTrainer(batch=16, lr=0.05, seed=5)
        for _ in range(40):
            tr.train_step()
        inc = tr.model()
        for a, b in zip(model.weights, inc.weights):
            self.assertEqual(a, b)

    def test_batch_change_mid_run(self) -> None:
        tr = ProxyTrainer(batch=8, lr=0.05, seed=0)
        tr.train_step()
        tr.set_batch(32)
        loss = tr.train_step()
        self.assertEqual(tr.step, 2)
        self.assertGreaterEqual(loss, 0.0)
        with self.assertRaises(BatchError):
            tr.set_batch(0)
        self.assertEqual(tr.batch, 32)


class PreviewImageTests(unittest.TestCase):
    def test_sphere_inputs(self) -> None:
        size = 32
        px = sphere_inputs(size)
        self.assertEqual(len(px), size * size)
        inside = [p for p in px if p is not None]
        self.assertGreater(len(inside), size * size // 2)
        self.assertIsNone(px[0])
        for p in inside:
            self.assertEqual(len(p), 5)
            for v in p[:4]:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)

    def test_three_panes_and_residual(self) -> None:
        size = 32
        sp = SpherePreview(size)
        tr = ProxyTrainer(batch=16, seed=1)
        net = sp.evaluate(tr.model())
        width, height, rgb = sp.render(net, residual_scale=10.0)
        self.assertEqual((width, height), (size * 3 + 2 * GAP, size))
        self.assertEqual(len(rgb), width * height * 3)
        # Reference pane is not blank inside the sphere.
        cx = size // 2
        i = (cx * width + cx) * 3
        self.assertNotEqual(tuple(rgb[i:i + 3]), (28, 28, 32))
        # Residual of the reference against itself is black inside the sphere.
        same = sp.render(sp.reference, residual_scale=10.0)[2]
        j = (cx * width + 2 * (size + GAP) + cx) * 3
        self.assertEqual(tuple(same[j:j + 3]), (0, 0, 0))
        for mode in DISPLAY_MODES:
            w2, h2, rgb2 = sp.render(net, residual_scale=4.0, mode=mode)
            self.assertEqual((w2, h2, len(rgb2)), (width, height, len(rgb)))
        self.assertTrue(ppm_bytes(width, height, rgb).startswith(b"P6\n"))


if __name__ == "__main__":
    unittest.main()
