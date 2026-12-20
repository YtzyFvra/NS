"""Read an NS package, validate its manifest and weights, and verify test vectors with CPU forward."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from ns.forward import encode_and_forward
from ns.package import REQUIRED_MANIFEST_FIELDS, ManifestError, load_package


def _allclose(a: list[float], b: list[float], atol: float, rtol: float) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if math.isnan(x) or math.isnan(y):
            return False
        if abs(x - y) > atol + rtol * abs(y):
            return False
    return True


def check_package(package_dir: Path) -> tuple[int, int, list[str]]:
    """Return (passed, failed, messages). Any validation or test-vector error counts as failed."""
    try:
        doc, weights = load_package(package_dir)
    except ManifestError as e:
        return 0, 1, [f"FAIL manifest: {e}"]
    except OSError as e:
        return 0, 1, [f"FAIL package: {e}"]

    passed = 1
    failed = 0
    messages: list[str] = [
        "PASS manifest: required fields present and valid ("
        + ", ".join(REQUIRED_MANIFEST_FIELDS)
        + ")"
    ]
    messages.append(
        f"PASS weights: length matches layer_sizes {doc['layer_sizes']} ({doc['dtype']}, {doc['weight_layout']})"
    )
    passed += 1

    num_freq = int(doc["encoding"]["num_frequencies"])
    default_tol = doc.get("test_tolerance") or {}
    default_atol = float(default_tol.get("atol", 1e-4))
    default_rtol = float(default_tol.get("rtol", 1e-3))

    for i, tv in enumerate(doc["test_vectors"]):
        name = tv.get("name", f"test_vectors[{i}]")
        inp = [float(v) for v in tv["input"]]
        expected = [float(v) for v in tv["expected_output"]]
        atol = float(tv.get("atol", default_atol))
        rtol = float(tv.get("rtol", default_rtol))
        got = encode_and_forward(inp, weights, num_freq)
        if _allclose(got, expected, atol, rtol):
            passed += 1
            messages.append(f"PASS {name}")
        else:
            failed += 1
            messages.append(
                f"FAIL {name}: got={[round(x, 6) for x in got]} expected={[round(x, 6) for x in expected]}"
            )
    return passed, failed, messages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="ns-check-package",
        description="Validate an NS package manifest and weights, then recompute its test vectors on the CPU.",
    )
    p.add_argument("package_dir", type=Path)
    args = p.parse_args(argv)
    try:
        passed, failed, messages = check_package(args.package_dir)
    except Exception as e:  # unexpected error
        print(f"error: {e}", file=sys.stderr)
        return 2
    for m in messages:
        print(m)
    print(f"summary: passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
