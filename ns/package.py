"""NS package: manifest.json + weights.bin (float32 row-major layers)."""

from __future__ import annotations

import json
import math
import struct
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ns.forward import MLPSpec, MLPWeights

FORMAT_VERSION = 1
KIND = "ns"

# Manifest fields a runtime must validate before using an NS package.
REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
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
)
SUPPORTED_FORMAT_VERSIONS = (1,)
SUPPORTED_DTYPES = ("float32",)
SUPPORTED_WEIGHT_LAYOUTS = ("row_major",)
SUPPORTED_ENCODINGS = ("frequency",)
SUPPORTED_ACTIVATIONS = ("relu",)
SUPPORTED_OUTPUT_POSTPROCESS = ("none",)


class ManifestError(ValueError):
    """A manifest or weights file does not satisfy the NS package format."""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_number_list(v: Any) -> bool:
    return isinstance(v, list) and all(_is_number(x) for x in v)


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
    """Read manifest.json and validate the fields required by the format."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ManifestError(f"manifest.json is not valid JSON: {e}") from e
    validate_manifest(doc)
    return doc


def validate_manifest(doc: Any) -> None:
    """Validate the manifest fields a runtime must check when loading an NS package.

    Raises ManifestError on the first problem. See docs/package-format.md.
    """
    if not isinstance(doc, dict):
        raise ManifestError("manifest.json must contain a JSON object")

    missing = [f for f in REQUIRED_MANIFEST_FIELDS if f not in doc]
    if missing:
        raise ManifestError("missing required field(s): " + ", ".join(missing))

    fv = doc["format_version"]
    if not _is_int(fv) or fv not in SUPPORTED_FORMAT_VERSIONS:
        raise ManifestError(
            f"unsupported format_version: {fv!r} (supported: {list(SUPPORTED_FORMAT_VERSIONS)})"
        )
    if doc["kind"] != KIND:
        raise ManifestError(f"expected kind={KIND!r}, got {doc['kind']!r}")

    sizes = doc["layer_sizes"]
    if (
        not isinstance(sizes, list)
        or len(sizes) < 2
        or not all(_is_int(s) and s > 0 for s in sizes)
    ):
        raise ManifestError(
            f"layer_sizes must be a list of at least two positive integers, got {sizes!r}"
        )

    if doc["weight_layout"] not in SUPPORTED_WEIGHT_LAYOUTS:
        raise ManifestError(
            f"unsupported weight_layout: {doc['weight_layout']!r} "
            f"(supported: {list(SUPPORTED_WEIGHT_LAYOUTS)})"
        )
    if doc["dtype"] not in SUPPORTED_DTYPES:
        raise ManifestError(
            f"unsupported dtype: {doc['dtype']!r} (supported: {list(SUPPORTED_DTYPES)})"
        )

    wf = doc.get("weights_file", "weights.bin")
    if (
        not isinstance(wf, str)
        or not wf
        or PurePosixPath(wf).is_absolute()
        or PureWindowsPath(wf).is_absolute()
        or PureWindowsPath(wf).drive
        or ".." in PurePosixPath(wf).parts
        or ".." in PureWindowsPath(wf).parts
    ):
        raise ManifestError(f"weights_file must be a relative path inside the package, got {wf!r}")

    inputs = doc["inputs"]
    if not isinstance(inputs, list) or not inputs:
        raise ManifestError("inputs must be a non-empty list")
    for i, item in enumerate(inputs):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            raise ManifestError(f"inputs[{i}] must be an object with a non-empty string 'name'")
        rng = item.get("range")
        if not (_is_number_list(rng) and len(rng) == 2 and rng[0] <= rng[1]):
            raise ManifestError(f"inputs[{i}].range must be [min, max] with min <= max")

    outputs = doc["outputs"]
    if not isinstance(outputs, list) or not outputs:
        raise ManifestError("outputs must be a non-empty list")
    for i, item in enumerate(outputs):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            raise ManifestError(f"outputs[{i}] must be an object with a non-empty string 'name'")
    if len(outputs) != sizes[-1]:
        raise ManifestError(
            f"outputs has {len(outputs)} entries but layer_sizes ends with {sizes[-1]}"
        )

    enc = doc["encoding"]
    if not isinstance(enc, dict):
        raise ManifestError("encoding must be an object")
    if enc.get("type") not in SUPPORTED_ENCODINGS:
        raise ManifestError(
            f"unsupported encoding type: {enc.get('type')!r} (supported: {list(SUPPORTED_ENCODINGS)})"
        )
    nf = enc.get("num_frequencies")
    if not _is_int(nf) or nf < 1:
        raise ManifestError(f"encoding.num_frequencies must be a positive integer, got {nf!r}")
    raw_dim = enc.get("raw_dim", len(inputs))
    if not _is_int(raw_dim) or raw_dim != len(inputs):
        raise ManifestError(
            f"encoding.raw_dim {enc.get('raw_dim')!r} does not match inputs length {len(inputs)}"
        )
    encoded_dim = len(inputs) * 2 * nf
    if "encoded_dim" in enc and enc["encoded_dim"] != encoded_dim:
        raise ManifestError(
            f"encoding.encoded_dim {enc['encoded_dim']!r} != inputs * 2 * num_frequencies = {encoded_dim}"
        )
    if sizes[0] != encoded_dim:
        raise ManifestError(
            f"layer_sizes[0] {sizes[0]} != encoded input dimension {encoded_dim}"
        )

    if doc["activation"] not in SUPPORTED_ACTIVATIONS:
        raise ManifestError(
            f"unsupported activation: {doc['activation']!r} (supported: {list(SUPPORTED_ACTIVATIONS)})"
        )

    post = doc["output_postprocess"]
    if not isinstance(post, dict) or post.get("type") not in SUPPORTED_OUTPUT_POSTPROCESS:
        raise ManifestError(
            f"unsupported output_postprocess: {post!r} "
            f"(supported types: {list(SUPPORTED_OUTPUT_POSTPROCESS)})"
        )

    tol = doc.get("test_tolerance", {})
    if not isinstance(tol, dict):
        raise ManifestError("test_tolerance must be an object")
    for key in ("atol", "rtol"):
        if key in tol and not (_is_number(tol[key]) and tol[key] >= 0):
            raise ManifestError(f"test_tolerance.{key} must be a non-negative number")

    tvs = doc["test_vectors"]
    if not isinstance(tvs, list) or not tvs:
        raise ManifestError("test_vectors must be a non-empty list")
    for i, tv in enumerate(tvs):
        label = f"test_vectors[{i}]"
        if not isinstance(tv, dict):
            raise ManifestError(f"{label} must be an object")
        if "input" not in tv or "expected_output" not in tv:
            raise ManifestError(f"{label} must contain 'input' and 'expected_output'")
        if not _is_number_list(tv["input"]) or len(tv["input"]) != len(inputs):
            raise ManifestError(f"{label}.input must be a list of {len(inputs)} numbers")
        if not _is_number_list(tv["expected_output"]) or len(tv["expected_output"]) != sizes[-1]:
            raise ManifestError(f"{label}.expected_output must be a list of {sizes[-1]} numbers")
        for key in ("atol", "rtol"):
            if key in tv and not (_is_number(tv[key]) and tv[key] >= 0):
                raise ManifestError(f"{label}.{key} must be a non-negative number")


def expected_weight_count(layer_sizes: list[int]) -> int:
    """Number of float32 values: for each layer, rows*cols weights plus rows biases."""
    total = 0
    for i in range(len(layer_sizes) - 1):
        rows = layer_sizes[i + 1]
        cols = layer_sizes[i]
        total += rows * cols + rows
    return total


def expected_weight_bytes(layer_sizes: list[int], dtype: str = "float32") -> int:
    if dtype != "float32":
        raise ManifestError(f"unsupported dtype: {dtype!r}")
    return 4 * expected_weight_count(layer_sizes)


def pack_weights_f32(weights: MLPWeights) -> bytes:
    parts: list[bytes] = []
    for w, b in zip(weights.weights, weights.biases):
        parts.append(struct.pack(f"<{len(w)}f", *w))
        parts.append(struct.pack(f"<{len(b)}f", *b))
    return b"".join(parts)


def unpack_weights_f32(blob: bytes, layer_sizes: list[int], activation: str) -> MLPWeights:
    expected = expected_weight_bytes(layer_sizes)
    if len(blob) != expected:
        relation = "truncated" if len(blob) < expected else "too long"
        raise ManifestError(
            f"weights length mismatch ({relation}): weights file has {len(blob)} bytes, "
            f"layer_sizes {list(layer_sizes)} require {expected} bytes "
            f"({expected_weight_count(layer_sizes)} float32 values)"
        )
    spec = MLPSpec(layer_sizes=list(layer_sizes), activation=activation, weight_layout="row_major")
    offset = 0
    ws: list[list[float]] = []
    bs: list[list[float]] = []
    for i in range(len(layer_sizes) - 1):
        cols = layer_sizes[i]
        rows = layer_sizes[i + 1]
        n_w = rows * cols
        n_b = rows
        w = list(struct.unpack_from(f"<{n_w}f", blob, offset))
        offset += 4 * n_w
        b = list(struct.unpack_from(f"<{n_b}f", blob, offset))
        offset += 4 * n_b
        ws.append(w)
        bs.append(b)
    return MLPWeights(weights=ws, biases=bs, spec=spec)


def save_package(root: Path, doc: dict[str, Any], weights: MLPWeights) -> None:
    root.mkdir(parents=True, exist_ok=True)
    wf = doc.get("weights_file") or "weights.bin"
    (root / wf).write_bytes(pack_weights_f32(weights))
    write_manifest(root / "manifest.json", doc)


def load_package(root: Path) -> tuple[dict[str, Any], MLPWeights]:
    """Load and validate an NS package: manifest fields, then weights length."""
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ManifestError(f"manifest.json not found in {root}")
    doc = read_manifest(manifest_path)
    weights_path = root / (doc.get("weights_file") or "weights.bin")
    if not weights_path.is_file():
        raise ManifestError(f"weights file not found: {weights_path.name}")
    blob = weights_path.read_bytes()
    weights = unpack_weights_f32(blob, list(doc["layer_sizes"]), str(doc["activation"]))
    return doc, weights
