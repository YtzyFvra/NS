"""Fit pipeline_proxy_cheap_v1 with a tiny MLP and export an NS package.

Stdlib only. CPU. Developer-facing — not a player trainer UI.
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
# 5 features → frequency encode to 30 → 3 hidden×32 → 4 outputs.
NUM_FREQUENCIES = 3  # 5 * 2 * 3 = 30
HIDDEN = 32
NUM_HIDDEN_LAYERS = 3
OUT_DIM = 4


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


def train_proxy(
    steps: int = 4000,
    batch: int = 64,
    lr: float = 0.05,
    seed: int = 0,
) -> tuple[MLPWeights, list[dict]]:
    rng = random.Random(seed)
    in_dim = 5 * 2 * NUM_FREQUENCIES
    sizes = [in_dim] + [HIDDEN] * NUM_HIDDEN_LAYERS + [OUT_DIM]
    weights: list[list[float]] = []
    biases: list[list[float]] = []
    for i in range(len(sizes) - 1):
        w, b = _init_layer(sizes[i + 1], sizes[i], rng)
        weights.append(w)
        biases.append(b)
    spec = MLPSpec(layer_sizes=sizes, activation="relu", weight_layout="row_major")

    def forward_train(raw: list[float]) -> tuple[list[float], list[list[float]], list[list[float]]]:
        """Return output, pre-activations, activations (incl. input)."""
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

    for step in range(steps):
        # Accumulate grads
        g_w = [[0.0] * len(w) for w in weights]
        g_b = [[0.0] * len(b) for b in biases]
        loss = 0.0
        for _ in range(batch):
            raw = _sample_input(rng)
            target = pipeline_proxy_cheap_v1(raw)
            out, pres, acts = forward_train(raw)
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
        scale = lr / batch
        for li in range(len(weights)):
            for i in range(len(weights[li])):
                weights[li][i] -= scale * g_w[li][i]
            for i in range(len(biases[li])):
                biases[li][i] -= scale * g_b[li][i]
        if (step + 1) % max(1, steps // 5) == 0:
            print(f"step {step+1}/{steps} mse~{loss / batch:.6f}", flush=True)

    model = MLPWeights(weights=weights, biases=biases, spec=spec)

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
    return model, vectors


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ns-train-proxy")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    model, vectors = train_proxy(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed)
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
    save_package(args.out_dir, doc, model)
    print(f"wrote NS package: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
