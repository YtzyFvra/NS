"""NS package: manifest.json + weights.bin (float32 row-major layers)."""

from __future__ import annotations

import json
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ns.forward import MLPSpec, MLPWeights

FORMAT_VERSION = 1
KIND = "ns"


def new_manifest_skeleton(tool_name: str, tool_version: str) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "kind": KIND,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": {"name": tool_name, "version": tool_version},
        "material_class": "",
        "layer_sizes": [],
        "weight_layout": "row_major",
        "weights_file": "weights.bin",
        "dtype": "float32",
        "inputs": [],
        "outputs": [],
        "encoding": {},
        "activation": "relu",
        "output_postprocess": {"type": "none"},
        "reference_function": "",
        "disclaimer": (
            "The fitted target is a simple reference function used to exercise the "
            "training and export pipeline, not a finished material."
        ),
        "test_vectors": [],
        "test_tolerance": {"atol": 1e-4, "rtol": 1e-3},
    }


def write_manifest(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("kind") != KIND:
        raise ValueError(f"expected kind={KIND}, got {doc.get('kind')!r}")
    if int(doc.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {doc.get('format_version')!r}")
    return doc


def pack_weights_f32(weights: MLPWeights) -> bytes:
    parts: list[bytes] = []
    for w, b in zip(weights.weights, weights.biases):
        parts.append(struct.pack(f"<{len(w)}f", *w))
        parts.append(struct.pack(f"<{len(b)}f", *b))
    return b"".join(parts)


def unpack_weights_f32(blob: bytes, layer_sizes: list[int], activation: str) -> MLPWeights:
    spec = MLPSpec(layer_sizes=list(layer_sizes), activation=activation, weight_layout="row_major")
    offset = 0
    ws: list[list[float]] = []
    bs: list[list[float]] = []
    for i in range(len(layer_sizes) - 1):
        cols = layer_sizes[i]
        rows = layer_sizes[i + 1]
        n_w = rows * cols
        n_b = rows
        need = 4 * (n_w + n_b)
        if offset + need > len(blob):
            raise ValueError("weights.bin truncated")
        w = list(struct.unpack_from(f"<{n_w}f", blob, offset))
        offset += 4 * n_w
        b = list(struct.unpack_from(f"<{n_b}f", blob, offset))
        offset += 4 * n_b
        ws.append(w)
        bs.append(b)
    if offset != len(blob):
        raise ValueError(f"weights.bin has trailing bytes: {len(blob) - offset}")
    return MLPWeights(weights=ws, biases=bs, spec=spec)


def save_package(root: Path, doc: dict[str, Any], weights: MLPWeights) -> None:
    root.mkdir(parents=True, exist_ok=True)
    wf = doc.get("weights_file") or "weights.bin"
    (root / wf).write_bytes(pack_weights_f32(weights))
    write_manifest(root / "manifest.json", doc)


def load_package(root: Path) -> tuple[dict[str, Any], MLPWeights]:
    doc = read_manifest(root / "manifest.json")
    wf = root / (doc.get("weights_file") or "weights.bin")
    blob = wf.read_bytes()
    weights = unpack_weights_f32(blob, list(doc["layer_sizes"]), str(doc.get("activation", "relu")))
    return doc, weights
