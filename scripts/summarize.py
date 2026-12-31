#!/usr/bin/env python3
"""Reconcile a run manifest with recorded exits and timed CSVs. Requires Python 3.8+."""
import argparse
import contextlib
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def save(path, records, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def number(record, name):
    try:
        value = float(record[name])
    except (ValueError, KeyError, TypeError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def check_trial(out, plan, code):
    tag = plan["tag"]
    try:
        data = rows(out / (tag + ".csv"))
        if len(data) != 1:
            return {}, f"expected one timed row, found {len(data)}"
        row = data[0]
        if any(plan[k] != row.get(k) for k in ("case", "tag", "backend", "method", "mode")):
            return row, "manifest and CSV disagree"
        if row.get("status") != "ok":
            return row, row.get("reason") or "solver failure"
        if code != "0":
            return row, f"abnormal or unrecorded exit ({code})"
        if number(row, "total_ms") is None:
            return row, "invalid elapsed time"
        if plan["mode"] == "solve":
            mismatch = number(row, "final_mismatch")
            if mismatch is None or mismatch > 1e-8:
                return row, "final mismatch outside tolerance"
        apply = number(row, "apply_ms")
        n = number(row, "applications")
        if n and apply is not None:
            row["per_apply_ms"] = apply / n
        step_file = out / (tag + ".steps.csv")
        if plan["mode"] in ("fit", "linear") and step_file.is_file():
            steps = rows(step_file)
            if len(steps) == 1:
                for k in ("fit_ms", "device_fit_ms"):
                    row[k] = number(steps[0], k)
        return row, ""
    except (OSError, UnicodeError, csv.Error) as exc:
        return {}, str(exc)


METRICS = ("total_ms", "newton", "gmres", "setup_ms", "apply_ms", "applications",
           "per_apply_ms", "fit_ms", "device_fit_ms", "final_mismatch")
KEYS = ("case", "mode", "backend", "method", "variant")
RATIOS = ("S_alg", "ref_method", "ref_ms", "R_solver", "S_a", "efficiency", "cost_ms")


def aggregate(key, trials):
    result = dict(zip(KEYS, key))
    result.update(expected=len(trials), ok=sum(bool(row) for row in trials))
    if result["ok"] < result["expected"]:
        return result
    for metric in METRICS:
        values = [number(row, metric) for row in trials]
        if None in values:
            continue
        result[metric] = median(values)
        if len(values) >= 2:
            q1, _, q3 = quantiles(values, n=4, method="inclusive")
            result[metric + "_iqr"] = q3 - q1
    # A converged start measures a mismatch check, not a linear solve.
    result["has_steps"] = all(number(row, "newton") for row in trials)
    return result


def add_ratios(summary):
    def time(key):
        row = summary.get(key, {})
        return row.get("total_ms") if row.get("has_steps") else None

    for key, row in summary.items():
        case, mode, backend, method, variant = key
        if mode == "fit" and backend == "cpu" and variant.startswith("t"):
            t = row.get("fit_ms")
            t1 = summary.get((case, mode, backend, method, "t1"), {}).get("fit_ms")
            if t and t1:
                a = int(variant[1:])
                row.update(S_a=t1 / t, efficiency=t1 / t / a, cost_ms=t * a)
        if mode != "solve" or backend != "gpu" or not time(key):
            continue
        gpu = time(key)
        seq = time((case, mode, "cpu", method, variant))
        if seq and method in ("one", "two", "cost", "loss", "gain", "mapped"):
            row["S_alg"] = seq / gpu
        # Match the start and forcing policy, regardless of ILU ordering.
        policy = variant.split("_")[0]
        if policy not in ("default", "tight", "adaptive", "supplied"):
            continue
        refs = []
        for name, suffix in (("klu", ""), ("ilu", ""), ("ilu", "_rcm")):
            value = time((case, mode, "cpu", name, policy + suffix))
            if value:
                refs.append((value, name + suffix))
        if refs:
            best, name = min(refs)
            row.update(ref_method=name, ref_ms=best, R_solver=best / gpu)


def compare_smoke(out, plan, failures):
    # Keep trial failures separate from numerical disagreements. Failed
    # solves can still have a state file containing the last iterate.
    from compare import compare, load

    failed = {item["tag"] for item in failures}
    pairs = defaultdict(dict)
    for item in plan:
        key = tuple(item[k] for k in ("case", "method", "variant", "mode", "rep"))
        pairs[key][item["backend"]] = item["tag"]
    checks = errors = 0
    log = out / "comparisons.txt"
    with log.open("w") as stream, contextlib.redirect_stdout(stream):
        for key, tags in sorted(pairs.items()):
            if "cpu" not in tags or "gpu" not in tags:
                print("SKIP single backend", *key)
                continue
            if failed.intersection(tags.values()):
                print("SKIP failed trial", *key)
                continue
            for suffix in (("tiles", "inverse") if key[3] == "fit" else ("state",)):
                print("Comparing", *key, suffix)
                checks += 1
                try:
                    a, b = [load(out / f"{tags[d]}.{suffix}.csv") for d in ("cpu", "gpu")]
                    ok = compare(a, b, 1e-8, 1e-8)
                except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
                    print(exc)
                    ok = False
                print("PASS" if ok else "FAIL")
                errors += int(not ok)
    print(f"{checks-errors}/{checks} CPU/GPU comparisons passed. See {log}.")
    return errors


def main(out, strict=False, smoke=False):
    plan = rows(out / "plan.csv")
    exits = {item["tag"]: item["exit"] for item in rows(out / "exits.csv")}
    groups = defaultdict(list)
    failures = []
    for item in plan:
        tag = item["tag"]
        row, reason = check_trial(out, item, exits.get(tag))
        if reason:
            failures.append(dict(tag=tag, reason=reason, exit=exits.get(tag),
                                 elapsed_ms=row.get("total_ms"),
                                 final_mismatch=row.get("final_mismatch")))
        groups[tuple(item[k] for k in KEYS)].append(None if reason else row)
    summary = {k: aggregate(k, groups[k]) for k in sorted(groups)}
    add_ratios(summary)
    for item in summary.values():
        item.pop("has_steps", None)
    metrics = tuple(name for k in METRICS for name in (k, k + "_iqr"))
    save(out / "summary.csv", summary.values(), KEYS + ("expected", "ok") + metrics + RATIOS)
    save(out / "failures.csv", failures, ("tag", "reason", "exit", "elapsed_ms", "final_mismatch"))
    print(f"{len(plan)-len(failures)}/{len(plan)} valid trials. See {out}/summary.csv "
          f"and {out}/failures.csv.")
    errors = compare_smoke(out, plan, failures) if smoke else 0
    return int(bool(errors or (strict and (failures or not plan))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--strict", action="store_true", help="Fail if any planned trial failed")
    parser.add_argument("--compare-smoke", action="store_true", help="Check paired smoke exports")
    args = parser.parse_args()
    raise SystemExit(main(args.out, args.strict, args.compare_smoke))
