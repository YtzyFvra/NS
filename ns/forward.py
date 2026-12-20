"""Plain matmul MLP forward. Stdlib only. No vendor extensions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def matvec_row_major(weight: Sequence[float], rows: int, cols: int, x: Sequence[float], bias: Sequence[float]) -> list[float]:
    """y = W @ x + b, W stored row-major (len = rows*cols)."""
    if len(weight) != rows * cols:
        raise ValueError(f"weight length {len(weight)} != rows*cols {rows*cols}")
    if len(x) != cols:
        raise ValueError(f"x length {len(x)} != cols {cols}")
    if len(bias) != rows:
        raise ValueError(f"bias length {len(bias)} != rows {rows}")
    out = [0.0] * rows
    for r in range(rows):
        s = bias[r]
        base = r * cols
        for c in range(cols):
            s += weight[base + c] * x[c]
        out[r] = s
    return out


def relu(v: Sequence[float]) -> list[float]:
    return [x if x > 0.0 else 0.0 for x in v]


def frequency_encode(x: Sequence[float], num_frequencies: int) -> list[float]:
    """Map each scalar to [sin(2^k*pi*x), cos(2^k*pi*x)] for k=0..F-1 → len = len(x)*2*F."""
    out: list[float] = []
    for val in x:
        for k in range(num_frequencies):
            freq = (2.0 ** k) * math.pi * val
            out.append(math.sin(freq))
            out.append(math.cos(freq))
    return out


@dataclass
class MLPSpec:
    layer_sizes: list[int]  # including input and output, AFTER encoding
    activation: str = "relu"
    weight_layout: str = "row_major"


@dataclass
class MLPWeights:
    """Flat arrays per layer: weights[i] is row-major for layer i (sizes[i] -> sizes[i+1])."""

    weights: list[list[float]]
    biases: list[list[float]]
    spec: MLPSpec

    def forward(self, x: Sequence[float]) -> list[float]:
        h = list(x)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            rows = self.spec.layer_sizes[i + 1]
            cols = self.spec.layer_sizes[i]
            h = matvec_row_major(w, rows, cols, h, b)
            if i != last:
                if self.spec.activation == "relu":
                    h = relu(h)
                elif self.spec.activation == "none":
                    pass
                else:
                    raise ValueError(f"unknown activation {self.spec.activation}")
        return h


def encode_and_forward(
    raw_inputs: Sequence[float],
    weights: MLPWeights,
    num_frequencies: int,
) -> list[float]:
    enc = frequency_encode(raw_inputs, num_frequencies)
    if len(enc) != weights.spec.layer_sizes[0]:
        raise ValueError(
            f"encoded dim {len(enc)} != network input {weights.spec.layer_sizes[0]}"
        )
    return weights.forward(enc)
