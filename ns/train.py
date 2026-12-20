"""Fit pipeline_proxy_cheap_v1 with a tiny MLP and export an NS package.

Stdlib only. CPU. Developer-facing. The optional preview window
(preview flag of python -m ns) is a developer view of the same training loop.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

from ns import __version__
from ns.forward import MLPSpec, MLPWeights, encode_and_forward, frequency_encode, relu
from ns.package import new_manifest_skeleton, save_package
from ns.proxy import INPUT_DEFS, OUTPUT_DEFS, pipeline_proxy_cheap_v1

# Match RTXNS Disney-sample consensus geometry of the small net:
# 5 features -> frequency encode to 30 -> 3 hidden x 32 -> 4 outputs.
NUM_FREQUENCIES = 3  # 5 * 2 * 3 = 30
HIDDEN = 32
NUM_HIDDEN_LAYERS = 3
OUT_DIM = 4

DEFAULT_BATCH = 64
# Upper bound for --batch. Training is pure Python on the CPU, so a very large
# batch only costs host RAM and step time; the bound turns an accidental huge
# value into a clear error instead of an apparent hang or MemoryError.
MAX_BATCH = 1 << 16

BATCH_HELP = (
    "number of training samples per step (default: %(default)s, allowed: 1.."
    f"{MAX_BATCH}). Training runs in pure Python on the CPU and does not use "
    "video memory, so --batch sets samples per step; it does not limit GPU memory"
)


class BatchError(ValueError):
    """Raised when the batch size is not a usable number of samples per step."""


def validate_batch(batch: int) -> int:
    """Return batch if it is valid, otherwise raise BatchError with a clear message."""
    if isinstance(batch, bool) or not isinstance(batch, int):
        raise BatchError(
            f"batch must be an integer number of samples per step, got {batch!r}"
        )
    if batch < 1:
        raise BatchError(f"batch must be at least 1 sample per step, got {batch}")
    if batch > MAX_BATCH:
        raise BatchError(
            f"batch {batch} is too large; the maximum is {MAX_BATCH} samples per step"
        )
    return batch


def _init_layer(rows: int, cols: int, rng: random.Random) -> tuple[list[float], list[float]]:
    # Xavier-ish uniform
    limit = math.sqrt(6.0 / (rows + cols))
    w = [rng.uniform(-limit, limit) for _ in range(rows * cols)]
    b = [0.0] * rows
    return w, b


def _sample_input(rng: random.Random) -> list[float]:
    return [
        rng.random(),  # NdotL
        0.05 + 0.95 * rng.random(),  # NdotV
        rng.random(),  # NdotH
        rng.random(),  # LdotH
        0.04 + 0.96 * rng.random(),  # roughness
    ]


class ProxyTrainer:
    """Incremental SGD trainer for pipeline_proxy_cheap_v1.

    train_proxy runs this to completion; the preview window runs the same
    steps one at a time so the panes can follow training.
    """

    def __init__(self, batch: int = DEFAULT_BATCH, lr: float = 0.05, seed: int = 0) -> None:
        self.batch = validate_batch(batch)
        self.lr = float(lr)
        self.seed = seed
        self.rng = random.Random(seed)
        in_dim = 5 * 2 * NUM_FREQUENCIES
        self.sizes = [in_dim] + [HIDDEN] * NUM_HIDDEN_LAYERS + [OUT_DIM]
        self.weights: list[list[float]] = []
        self.biases: list[list[float]] = []
        for i in range(len(self.sizes) - 1):
            w, b = _init_layer(self.sizes[i + 1], self.sizes[i], self.rng)
            self.weights.append(w)
            self.biases.append(b)
        self.step = 0
        self.last_loss: float | None = None

    def set_batch(self, batch: int) -> None:
        self.batch = validate_batch(batch)

    def model(self) -> MLPWeights:
        spec = MLPSpec(layer_sizes=list(self.sizes), activation="relu", weight_layout="row_major")
        return MLPWeights(
            weights=[list(w) for w in self.weights],
            biases=[list(b) for b in self.biases],
            spec=spec,
        )

    def _forward_train(self, raw: list[float]) -> tuple[list[float], list[list[float]], list[list[float]]]:
        """Return output, pre-activations, activations (incl. input)."""
        weights = self.weights
        biases = self.biases
        sizes = self.sizes
        h = frequency_encode(raw, NUM_FREQUENCIES)
        acts = [h]
        pres: list[list[float]] = []
        for li, (w, b) in enumerate(zip(weights, biases)):
            rows = sizes[li + 1]
            cols = sizes[li]
            pre = [0.0] * rows
            for r in range(rows):
                s = b[r]
                base = r * cols
                for c in range(cols):
                    s += w[base + c] * h[c]
                pre[r] = s
            pres.append(pre)
            if li != len(weights) - 1:
                h = relu(pre)
            else:
                h = list(pre)
            acts.append(h)
        return h, pres, acts

    def train_step(self) -> float:
        """Run one SGD step over self.batch samples. Returns the step MSE."""
        weights = self.weights
        biases = self.biases
        sizes = self.sizes
        batch = self.batch
        # Accumulate grads
        g_w = [[0.0] * len(w) for w in weights]
        g_b = [[0.0] * len(b) for b in biases]
        loss = 0.0
        for _ in range(batch):
            raw = _sample_input(self.rng)
            target = pipeline_proxy_cheap_v1(raw)
            out, pres, acts = self._forward_train(raw)
            # dL/dout
            delta = [out[i] - target[i] for i in range(OUT_DIM)]
            loss += sum(d * d for d in delta) / OUT_DIM
            # backprop
            for li in range(len(weights) - 1, -1, -1):
                rows = sizes[li + 1]
                cols = sizes[li]
                w = weights[li]
                x = acts[li]
                # grad w,b
                for r in range(rows):
                    g_b[li][r] += delta[r]
                    base = r * cols
                    for c in range(cols):
                        g_w[li][base + c] += delta[r] * x[c]
                if li == 0:
                    break
                # delta to previous activation with ReLU
                prev_pre = pres[li - 1]
                new_delta = [0.0] * cols
                for r in range(rows):
                    base = r * cols
                    for c in range(cols):
                        new_delta[c] += w[base + c] * delta[r]
                # cols here is size of previous layer output = sizes[li]
                # Apply ReLU mask from previous layer pre-activation
                # previous layer index is li-1; its pre is pres[li-1], length sizes[li]
                for c in range(cols):
                    if prev_pre[c] <= 0.0:
                        new_delta[c] = 0.0
                delta = new_delta
        scale = self.lr / batch
        for li in range(len(weights)):
            for i in range(len(weights[li])):
                weights[li][i] -= scale * g_w[li][i]
            for i in range(len(biases[li])):
                biases[li][i] -= scale * g_b[li][i]
        self.step += 1
        self.last_loss = loss / batch
        return self.last_loss


def build_test_vectors(model: MLPWeights) -> list[dict]:
    # Build test vectors from fixed seeds
    vectors = []
    tv_rng = random.Random(12345)
    for i in range(8):
        raw = _sample_input(tv_rng)
        expected = encode_and_forward(raw, model, NUM_FREQUENCIES)
        vectors.append(
            {
                "name": f"proxy_tv_{i}",
                "input": raw,
                "expected_output": expected,
                "atol": 1e-4,
                "rtol": 1e-3,
            }
        )
    return vectors


def train_proxy(
    steps: int = 4000,
    batch: int = 64,
    lr: float = 0.05,
    seed: int = 0,
) -> tuple[MLPWeights, list[dict]]:
    trainer = ProxyTrainer(batch=batch, lr=lr, seed=seed)
    for step in range(steps):
        loss = trainer.train_step()
        if (step + 1) % max(1, steps // 5) == 0:
            print(f"step {step+1}/{steps} mse~{loss:.6f}", flush=True)

    model = trainer.model()
    return model, build_test_vectors(model)


def write_trained_package(out_dir: Path, model: MLPWeights, vectors: list[dict]) -> None:
    doc = new_manifest_skeleton("ns-train-proxy", __version__)
    doc["material_class"] = "pipeline_proxy_cheap_v1"
    doc["layer_sizes"] = model.spec.layer_sizes
    doc["inputs"] = INPUT_DEFS
    doc["outputs"] = OUTPUT_DEFS
    doc["encoding"] = {
        "type": "frequency",
        "num_frequencies": NUM_FREQUENCIES,
        "raw_dim": 5,
        "encoded_dim": 5 * 2 * NUM_FREQUENCIES,
        "formula": "for each input x, for k in 0..F-1: sin(2^k*pi*x), cos(2^k*pi*x)",
    }
    doc["activation"] = "relu"
    doc["output_postprocess"] = {"type": "none"}
    doc["reference_function"] = (
        "pipeline_proxy_cheap_v1 — cheap analytic 5→4 stand-in for training/export practice only"
    )
    doc["test_vectors"] = vectors
    save_package(out_dir, doc, model)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ns-train-proxy",
        description=(
            "Fit the reference function pipeline_proxy_cheap_v1 with a small MLP "
            "on the CPU and export an NS package. Add --preview to open the "
            "three-pane preview window."
        ),
    )
    p.add_argument("--out-dir", type=Path, default=None,
                   help="package output directory (required unless --preview is used)")
    p.add_argument("--steps", type=int, default=4000, help="training steps (default: %(default)s)")
    p.add_argument("--batch", type=int, default=DEFAULT_BATCH, help=BATCH_HELP)
    p.add_argument("--lr", type=float, default=0.05, help="learning rate (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default: %(default)s)")
    g = p.add_argument_group("preview window")
    g.add_argument("--preview", action="store_true",
                   help="open the preview window: reference, network and residual panes "
                        "of pipeline_proxy_cheap_v1 on a shaded sphere, plus a Setting panel")
    g.add_argument("--preview-steps", type=int, default=None,
                   help="with --preview: stop training after this many steps "
                        "(default: keep training until the window is closed)")
    g.add_argument("--preview-size", type=int, default=96,
                   help="with --preview: sphere image size in pixels (default: %(default)s, 32..256)")
    g.add_argument("--preview-refresh", type=int, default=25,
                   help="with --preview: recompute the panes every N steps (default: %(default)s)")
    g.add_argument("--residual-scale", type=float, default=10.0,
                   help="with --preview: residual amplification (default: %(default)s)")
    g.add_argument("--preview-exit-after", type=float, default=None,
                   help="with --preview: close the window after this many seconds")
    g.add_argument("--preview-save", type=Path, default=None,
                   help="with --preview: save the three panes as a PPM image when the window closes")
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)

    try:
        validate_batch(args.batch)
    except BatchError as exc:
        print(f"error: --batch: {exc}", file=sys.stderr)
        return 2
    if args.steps < 0:
        print(f"error: --steps must be >= 0, got {args.steps}", file=sys.stderr)
        return 2
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        print(f"error: --lr must be a positive finite number, got {args.lr}", file=sys.stderr)
        return 2

    if args.preview:
        if args.preview_steps is not None and args.preview_steps < 0:
            print(f"error: --preview-steps must be >= 0, got {args.preview_steps}", file=sys.stderr)
            return 2
        if not (32 <= args.preview_size <= 256):
            print(f"error: --preview-size must be between 32 and 256, got {args.preview_size}",
                  file=sys.stderr)
            return 2
        if args.preview_refresh < 1:
            print(f"error: --preview-refresh must be >= 1, got {args.preview_refresh}", file=sys.stderr)
            return 2
        if not math.isfinite(args.residual_scale) or args.residual_scale <= 0.0:
            print(f"error: --residual-scale must be a positive finite number, got {args.residual_scale}",
                  file=sys.stderr)
            return 2
        try:
            from ns.preview import run_preview
        except ImportError as exc:
            print(f"error: the preview window needs tkinter, which is not available: {exc}",
                  file=sys.stderr)
            return 2
        return run_preview(
            batch=args.batch,
            lr=args.lr,
            seed=args.seed,
            max_steps=args.preview_steps,
            size=args.preview_size,
            refresh_every=args.preview_refresh,
            residual_scale=args.residual_scale,
            exit_after=args.preview_exit_after,
            save_path=args.preview_save,
            out_dir=args.out_dir,
        )

    if args.out_dir is None:
        p.error("--out-dir is required (or pass --preview to open the preview window)")

    model, vectors = train_proxy(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed)
    write_trained_package(args.out_dir, model, vectors)
    print(f"wrote NS package: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
