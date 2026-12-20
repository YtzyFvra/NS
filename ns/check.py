"""Read an NS package and verify test vectors with CPU forward."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from ns.forward import encode_and_forward
from ns.package import load_package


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
    doc, weights = load_package(package_dir)
    passed = 0
    failed = 0
    messages: list[str] = []
    if doc.get("kind") != "ns":
        return 0, 1, [f"FAIL kind: expected ns, got {doc.get('kind')}"]
    if doc.get("weight_layout") != "row_major":
        failed += 1
        messages.append(f"FAIL weight_layout: {doc.get('weight_layout')}")
    else:
        passed += 1
        messages.append("PASS weight_layout=row_major")

    enc = doc.get("encoding") or {}
    num_freq = int(enc.get("num_frequencies", 3))
    default_tol = doc.get("test_tolerance") or {}
    default_atol = float(default_tol.get("atol", 1e-4))
    default_rtol = float(default_tol.get("rtol", 1e-3))

    for tv in doc.get("test_vectors") or []:
        name = tv.get("name", "?")
        inp = tv.get("input")
        expected = tv.get("expected_output")
        atol = float(tv.get("atol", default_atol))
        rtol = float(tv.get("rtol", default_rtol))
        if inp is None or expected is None:
            failed += 1
            messages.append(f"FAIL {name}: missing input/expected_output")
            continue
        got = encode_and_forward(inp, weights, num_freq)
        if _allclose(got, [float(v) for v in expected], atol, rtol):
            passed += 1
            messages.append(f"PASS {name}")
        else:
            failed += 1
            messages.append(
                f"FAIL {name}: got={[round(x,6) for x in got]} expected={[round(float(x),6) for x in expected]}"
            )
    return passed, failed, messages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ns-check-package")
    p.add_argument("package_dir", type=Path)
    args = p.parse_args(argv)
    try:
        passed, failed, messages = check_package(args.package_dir)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for m in messages:
        print(m)
    print(f"summary: passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
