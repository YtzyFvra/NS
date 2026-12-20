"""Cheap pipeline stand-in reference function.

This is intentionally a simple analytic 5→4 map used to exercise the training /
export path. It is a simple reference function, not a finished material.
"""

from __future__ import annotations

import math
from typing import Sequence

# Input order matches the RTXNS Disney-sample consensus feature list:
# N·L, N·V, N·H, L·H, roughness
INPUT_DEFS = [
    {"name": "NdotL", "range": [0.0, 1.0], "meaning": "n·l clamped"},
    {"name": "NdotV", "range": [0.0, 1.0], "meaning": "n·v clamped"},
    {"name": "NdotH", "range": [0.0, 1.0], "meaning": "n·h clamped"},
    {"name": "LdotH", "range": [0.0, 1.0], "meaning": "l·h clamped"},
    {"name": "roughness", "range": [0.04, 1.0], "meaning": "perceptual roughness"},
]

# Output stand-ins for ((1/π)ss, Gs·Ds, FH, 0.25·Gr·Fr·Dr) — names only, cheap formulas.
OUTPUT_DEFS = [
    {"name": "diffuse_ss_over_pi", "meaning": "cheap stand-in for (1/π)·ss"},
    {"name": "spec_D_G", "meaning": "cheap stand-in for Gs·Ds"},
    {"name": "fresnel_H", "meaning": "cheap stand-in for FH"},
    {"name": "clearcoat_term", "meaning": "cheap stand-in for 0.25·Gr·Fr·Dr"},
]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def pipeline_proxy_cheap_v1(inputs: Sequence[float]) -> list[float]:
    """Return 4 floats. Marked as pipeline proxy — not production BRDF."""
    if len(inputs) != 5:
        raise ValueError("expected 5 inputs")
    ndl, ndv, ndh, ldh, rough = [float(v) for v in inputs]
    ndl = _clamp01(ndl)
    ndv = max(1e-4, _clamp01(ndv))
    ndh = _clamp01(ndh)
    ldh = _clamp01(ldh)
    rough = min(1.0, max(0.04, rough))

    # Extremely simplified diffuse-ish and specular-ish lobes for fitting practice.
    inv_pi = 1.0 / math.pi
    diffuse = inv_pi * ndl * (0.5 + 0.5 * ndv)
    a = rough * rough
    # Blinn-ish peak
    spec = (a + 2.0) * 0.125 * (ndh ** (2.0 / max(a, 1e-4))) * ndl
    fresnel = math.pow(1.0 - ldh, 5.0)
    clearcoat = 0.25 * (1.0 - rough) * fresnel * ndl
    return [diffuse, spec, fresnel, clearcoat]
