#!/usr/bin/env python3
"""Compare two matching pfbench state, inverse, or tile diagnostic CSVs by index."""
import argparse
import csv
import math
from pathlib import Path


def load(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if {"row", "col", "value"} <= set(fields):
            keys, metrics = ["row", "col"], ["value"]
        elif {"bus", "vm", "theta", "run"} <= set(fields):
            keys, metrics = ["run", "bus"], ["theta", "vm"]
        elif {"bus", "g0", "selected", "loss1"} <= set(fields):
            keys, metrics = ["bus"], [k for k in fields if k != "bus"]
        else:
            raise ValueError(f"{path} lacks recognized columns")
        rows = {}
        for r in reader:
            key = tuple(r[k] for k in keys)
            if key in rows:
                raise ValueError(f"{path} has duplicate key {key}")
            rows[key] = {m: float(r[m]) for m in metrics}
        if not rows:
            raise ValueError(f"{path} is empty")
        return rows


def compare(left, right, atol, rtol):
    if left.keys() != right.keys():
        raise ValueError(f"Different supports. Left only {len(left.keys() - right.keys())}, "
                         f"right only {len(right.keys() - left.keys())}")
    fields = next(iter(left.values())).keys()
    if fields != next(iter(right.values())).keys():
        raise ValueError("Incompatible columns")
    passed = True
    print(f"Matched {len(left)} entries")
    integer_fields = {"d", "p1", "q1", "p2", "q2", "eligible", "n", "selected", "degree"}
    for k in fields:
        worst = None
        maxerr = -1
        failed = count = 0
        for key in left:
            x, y = left[key][k], right[key][k]
            if k in ("vm", "g0", "loss1", "delta") and math.isnan(x) and math.isnan(y):
                continue  # PV magnitudes and inapplicable diagnostics can both be absent.
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Unexpected non-finite value in {k} at {key}")
            diff = abs(x - y)
            if k == "theta":
                diff = abs(math.remainder(diff, 2 * math.pi))
            tolerance = 0 if k in integer_fields else atol + rtol * max(abs(x), abs(y))
            count += 1
            failed += diff > tolerance
            if diff > maxerr:
                maxerr, worst = diff, key
        if count:
            print(f"{k}: {failed}/{count} outside tolerance. "
                  f"Max absolute error {maxerr:.7g} at {worst}")
            passed = passed and not failed
        else:
            print(f"{k}: unavailable on both sides")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()
    if any(v < 0 or not math.isfinite(v) for v in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    try:
        ok = compare(load(args.left), load(args.right), args.atol, args.rtol)
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as error:
        parser.error(str(error))
    raise SystemExit(0 if ok else 1)
