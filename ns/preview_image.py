"""Three-pane preview images for pipeline_proxy_cheap_v1 on a shaded sphere.

Stdlib only. Builds the network inputs for every pixel of a sphere seen from
the camera, evaluates the reference function and the current network, and
packs the reference, the network output and the amplified absolute residual
side by side. No window is needed, so this module is testable headless.
"""

from __future__ import annotations

import math
from typing import Sequence

from ns.forward import MLPWeights, encode_and_forward
from ns.proxy import OUTPUT_DEFS, pipeline_proxy_cheap_v1
from ns.train import NUM_FREQUENCIES

OUTPUT_NAMES = [d["name"] for d in OUTPUT_DEFS]

# Display choices: the four outputs as one RGB image (output 0, 1, 2 -> R, G, B),
# or a single output shown as grey.
DISPLAY_MODES = [OUTPUT_NAMES[0], "rgb"] + OUTPUT_NAMES[1:]
DEFAULT_DISPLAY = OUTPUT_NAMES[0]

# Fixed light and view for the preview sphere (view looks down +z).
_LIGHT = (0.45, 0.55, 0.70)
PREVIEW_ROUGHNESS = 0.35

BACKGROUND = (28, 28, 32)
GAP = 8
GAP_COLOR = (60, 60, 66)


def _normalize(v: Sequence[float]) -> tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v))
    return (v[0] / n, v[1] / n, v[2] / n)


def sphere_inputs(size: int, roughness: float = PREVIEW_ROUGHNESS) -> list[list[float] | None]:
    """Network inputs per pixel of a size x size image; None outside the sphere."""
    light = _normalize(_LIGHT)
    view = (0.0, 0.0, 1.0)
    half = _normalize(tuple(a + b for a, b in zip(light, view)))
    ldh = max(0.0, sum(a * b for a, b in zip(light, half)))
    out: list[list[float] | None] = []
    for y in range(size):
        py = 1.0 - 2.0 * (y + 0.5) / size
        for x in range(size):
            px = 2.0 * (x + 0.5) / size - 1.0
            r2 = px * px + py * py
            if r2 >= 1.0:
                out.append(None)
                continue
            n = (px, py, math.sqrt(1.0 - r2))
            ndl = max(0.0, sum(a * b for a, b in zip(n, light)))
            ndv = max(0.0, n[2])
            ndh = max(0.0, sum(a * b for a, b in zip(n, half)))
            out.append([ndl, ndv, ndh, ldh, roughness])
    return out


def _to_byte(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 1.0:
        return 255
    return int(v * 255.0 + 0.5)


def _channels(mode: str) -> list[int]:
    if mode == "rgb":
        return [0, 1, 2]
    return [OUTPUT_NAMES.index(mode)]


class SpherePreview:
    """Precomputed sphere inputs and reference outputs for one preview size."""

    def __init__(self, size: int = 96, roughness: float = PREVIEW_ROUGHNESS) -> None:
        self.size = size
        self.roughness = roughness
        self.inputs = sphere_inputs(size, roughness)
        self.reference: list[list[float] | None] = [
            None if raw is None else pipeline_proxy_cheap_v1(raw) for raw in self.inputs
        ]
        peak = 0.0
        for ref in self.reference:
            if ref is not None:
                peak = max(peak, max(ref))
        # Shared display scale for the reference and network panes.
        self.display_scale = peak if peak > 1e-6 else 1.0

    def evaluate(self, model: MLPWeights) -> list[list[float] | None]:
        return [
            None if raw is None else encode_and_forward(raw, model, NUM_FREQUENCIES)
            for raw in self.inputs
        ]

    def pane_mse(self, network: list[list[float] | None]) -> float:
        total = 0.0
        count = 0
        for ref, net in zip(self.reference, network):
            if ref is None or net is None:
                continue
            total += sum((a - b) * (a - b) for a, b in zip(ref, net)) / len(ref)
            count += 1
        return total / count if count else 0.0

    def render(
        self,
        network: list[list[float] | None],
        residual_scale: float = 10.0,
        mode: str = "rgb",
    ) -> tuple[int, int, bytes]:
        """Return (width, height, RGB bytes) of reference | network | residual."""
        if mode not in DISPLAY_MODES:
            raise ValueError(f"unknown display mode {mode!r}")
        chans = _channels(mode)
        size = self.size
        width = size * 3 + GAP * 2
        buf = bytearray(width * size * 3)
        inv = 1.0 / self.display_scale
        offsets = (0, size + GAP, 2 * (size + GAP))
        for y in range(size):
            row = y * width * 3
            for gx0, gx1 in ((size, size + GAP), (2 * size + GAP, 2 * size + 2 * GAP)):
                for x in range(gx0, gx1):
                    i = row + x * 3
                    buf[i:i + 3] = bytes(GAP_COLOR)
            for x in range(size):
                idx = y * size + x
                ref = self.reference[idx]
                net = network[idx]
                for pane in range(3):
                    i = row + (offsets[pane] + x) * 3
                    if ref is None or net is None:
                        buf[i:i + 3] = bytes(BACKGROUND)
                        continue
                    if pane == 2:
                        vals = [abs(net[c] - ref[c]) * residual_scale for c in chans]
                    else:
                        src = ref if pane == 0 else net
                        vals = [src[c] * inv for c in chans]
                    if len(vals) == 1:
                        g = _to_byte(vals[0])
                        buf[i] = buf[i + 1] = buf[i + 2] = g
                    else:
                        buf[i] = _to_byte(vals[0])
                        buf[i + 1] = _to_byte(vals[1])
                        buf[i + 2] = _to_byte(vals[2])
        return width, size, bytes(buf)


def ppm_bytes(width: int, height: int, rgb: bytes) -> bytes:
    return f"P6\n{width} {height}\n255\n".encode("ascii") + rgb
