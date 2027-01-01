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


STEP_SUMS = ("assembly_ms", "symbolic_ms", "fit_ms", "device_fit_ms", "select_ms",
             "linear_ms", "host_wait_ms", "transfer_ms", "fallback_ms", "layouts",
             "oversize", "fallback", "halvings", "cycles")
STEP_LAST = ("nnz", "eligible", "selected", "fill", "gain", "loss", "ratio")


def check_cycles(row, steps, flags):
    """Audit the shared CPU/CUDA restart policy and count logical CGS2 work."""
    m, limit, n = (int(row[k]) for k in ("restart", "limit", "n"))
    if min(m, limit, n) < 1:
        raise ValueError("invalid GMRES dimensions")
    for option, value in (("--restart", m), ("--limit", limit)):
        if option in flags and int(flags[flags.index(option) + 1]) != value:
            raise ValueError(f"{option} differs from manifest")
    if row["method"] == "klu" or not steps or row["mode"] == "fit":
        return
    work = 0
    for s in steps:
        lengths = [int(x) for x in s["cycle_lengths"].split()]
        residuals = [float(x) for x in s["cycle_residuals"].split()]
        it = int(s["gmres"])
        if (not lengths or len(lengths) != int(s["cycles"]) or len(lengths) != len(residuals)
                or int(s["checks"]) != len(lengths) or sum(lengths) != it or it > limit
                or any(x < 1 or x > m for x in lengths)
                or any(not math.isfinite(r) or r <= float(s["eta"]) for r in residuals[:-1])
                or residuals[-1] != float(s["linear_rel"])
                or (row["method"] != "none" and int(s["applications"]) != it + len(lengths))):
            raise ValueError(f"inconsistent GMRES history at step {s['k']}")
        work += sum(x * (x + 1) for x in lengths)
    row["cgs2_flops"] = 4 * n * work
    row["basis_bytes"] = 8 * n * (min(m, limit) + 1)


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
        log = out / (tag + ".log")
        if log.is_file() and "warmup failed:" in log.read_text(errors="replace"):
            return row, "warm-up failed before timed solve"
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
        if plan["mode"] in ("solve", "fit", "linear"):
            steps = rows(step_file)
            expected = number(row, "newton") if plan["mode"] == "solve" else 1
            if len(steps) != expected:
                return row, "step count disagrees with trial"
            for k, s in enumerate(steps):
                if s.get("valid") != "1" or number(s, "k") != k:
                    return row, f"invalid step {k}"
                if plan["mode"] != "fit":
                    rel, eta = number(s, "linear_rel"), number(s, "eta")
                    if rel is None or eta is None or rel > eta:
                        return row, f"linear residual outside tolerance at step {k}"
            if "restart" in row:  # Older pilot files lack cycle residuals.
                check_cycles(row, steps, plan.get("flags", "").split())
            if steps:
                for name in STEP_SUMS:
                    values = [number(s, name) for s in steps]
                    if None not in values:
                        row[name] = sum(values)
                for name in STEP_LAST:
                    row[name] = number(steps[-1], name)
                counts = [number(s, "gmres") for s in steps]
                if None in counts or sum(counts) != number(row, "gmres"):
                    return row, "inconsistent GMRES counts"
                row["peak_gmres"] = max(counts)
                row["_steps"] = steps
        return row, ""
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, csv.Error) as exc:
        return {}, str(exc)


METRICS = ("total_ms", "newton", "gmres", "setup_ms", "apply_ms", "applications",
           "per_apply_ms", "peak_gmres", "final_mismatch", "cgs2_flops", "basis_bytes") + STEP_SUMS + STEP_LAST
KEYS = ("case", "mode", "backend", "method", "variant")
RATIOS = ("S_alg", "ref_method", "ref_ms", "R_solver", "S_a", "efficiency", "cost_ms")


def aggregate(key, trials):
    result = dict(zip(KEYS, key))
    result.update(expected=len(trials), ok=sum(bool(row) for row in trials))
    if result["ok"] < result["expected"]:
        return result
    for field in ("restart", "limit", "n"):
        settings = {row.get(field) for row in trials}
        if len(settings) != 1:
            raise ValueError(f"mixed {field} in {key}")
        result[field] = settings.pop()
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
        if seq and method in ("one", "two", "cost", "loss", "gain", "mapped", "cap64"):
            row["S_alg"] = seq / gpu
        # Match the start and forcing policy, regardless of ILU ordering.
        policy = "default" if variant in ("delayed", "cap64", "cap64_immediate") else variant.split("_")[0]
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


def voltage_errors(state, baseline):
    if state.keys() != baseline.keys():
        raise ValueError("state indices differ")
    delta = {"theta": 0., "vm": 0.}
    for key, values in state.items():
        for field in delta:
            a, b = values[field], baseline[key][field]
            if field == "vm" and math.isnan(a) and math.isnan(b):
                continue
            diff = a - b
            if not math.isfinite(diff):
                raise ValueError("invalid voltage")
            if field == "theta":
                diff = math.remainder(diff, 2 * math.pi)
            delta[field] = max(delta[field], abs(diff))
    return delta


def check_states(out, groups):
    """Keep actual voltage differences in the small archive, even for GPU-only runs."""
    from compare import load

    by_case = defaultdict(list)
    for (case, mode, backend, method, variant), trials in groups.items():
        if mode == "solve":
            priority = {("cpu", "klu"): 0, ("cpu", "ilu"): 1, ("gpu", "cap64"): 2}
            for row in trials:
                if row:
                    by_case[case].append((priority.get((backend, method), 3), row["tag"], row))
    records = []
    for case, trials in by_case.items():
        baseline = None
        ref = ""
        for _, tag, row in sorted(trials):
            entry = dict(case=case, tag=tag, reference=ref)
            try:
                state = load(out / (tag + ".state.csv"))
                delta = voltage_errors(state, baseline if baseline is not None else state)
                if baseline is None:
                    baseline, ref = state, tag
                entry.update(reference=ref, max_angle_rad=delta["theta"], max_vm_pu=delta["vm"])
                row["_same_state"] = max(delta.values()) <= 1e-8
                entry["status"] = "ok" if row["_same_state"] else "review voltage difference"
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
                row["_same_state"] = False
                entry["status"] = str(exc)
            records.append(entry)
    save(out / "state-checks.csv", records,
         ("case", "tag", "reference", "max_angle_rad", "max_vm_pu", "status"))
    warnings = sum(r["status"] != "ok" for r in records)
    if warnings:
        print(f"{warnings} voltage checks need review. See {out}/state-checks.csv.")


def cap64_pairs(out, groups, summary):
    from compare import load

    records = []
    for k, trials in sorted(groups.items()):
        case, mode, device, method, variant = k
        if mode != "solve" or method != "cap64":
            continue
        delayed = variant == "delayed"
        other = (case, mode, device, "loss", "cap64" if delayed else "cap64_immediate")
        if other not in groups:
            continue
        rec = dict(case=case, backend=device, schedule="delayed" if delayed else "immediate",
                   static_ms=summary[k].get("total_ms"), dynamic_ms=summary[other].get("total_ms"))
        records.append(rec)
        runs = trials + groups[other]
        if not all(r and r.get("_steps") for r in runs) or len(trials) != len(groups[other]):
            rec["status"] = "incomplete"
            continue
        # Both selectors are restricted to the same eligible set. A subset
        # with its full cardinality must contain exactly the static members.
        def full_mask(s):
            return (s["selected"] == ("0" if delayed and s["k"] == "0" else s["eligible"]))
        def trace(r):
            return (r.get("restart"), r.get("limit"),
                    [(s["eligible"], s["nnz"], s["gmres"], s["cycle_lengths"], s["halvings"])
                     for s in r["_steps"]])
        if delayed and any(len(r["_steps"]) < 2 for r in runs):
            rec["status"] = "no second solve"
        elif not all(full_mask(s) for r in runs for s in r["_steps"]):
            rec["status"] = "different support"
        elif not all(trace(r) == trace(runs[0]) for r in runs):
            rec["status"] = "different work"
        else:
            # Compare the paired algorithms to each other. A third solver
            # can terminate at a slightly different voltage at the same tolerance.
            try:
                ref = load(out / (trials[0]["tag"] + ".state.csv"))
                errors = [voltage_errors(load(out / (r["tag"] + ".state.csv")), ref) for r in runs]
                rec.update(max_angle_rad=max(e["theta"] for e in errors),
                           max_vm_pu=max(e["vm"] for e in errors),
                           reference_review=int(not all(r["_same_state"] for r in runs)))
            except (OSError, ValueError, KeyError, TypeError, csv.Error):
                rec["status"] = "unreadable voltage"
                continue
            if max(rec["max_angle_rad"], rec["max_vm_pu"]) > 1e-8:
                rec["status"] = "different voltage"
            elif any(r["_profile"] for r in runs):
                rec["status"] = "profile only"
            elif not rec["static_ms"] or not rec["dynamic_ms"]:
                rec["status"] = "invalid time"
            else:
                rec.update(status="matched", dynamic_over_static=rec["dynamic_ms"] / rec["static_ms"])
    save(out / "cap64-pairs.csv", records,
         ("case", "backend", "schedule", "static_ms", "dynamic_ms", "status", "dynamic_over_static",
          "max_angle_rad", "max_vm_pu", "reference_review"))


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
        row["_profile"] = "--profile" in item.get("flags", "").split()
        if reason:
            failures.append(dict(tag=tag, reason=reason, exit=exits.get(tag),
                                 elapsed_ms=row.get("total_ms"),
                                 final_mismatch=row.get("final_mismatch")))
        groups[tuple(item[k] for k in KEYS)].append(None if reason else row)
    summary = {k: aggregate(k, groups[k]) for k in sorted(groups)}
    if any(k[3] == "cap64" for k in groups):
        check_states(out, groups)
        cap64_pairs(out, groups, summary)
        for key, group in groups.items():
            if any(r and (r["_profile"] or not r.get("_same_state", True)) for r in group):
                summary[key]["has_steps"] = False
    add_ratios(summary)
    for item in summary.values():
        item.pop("has_steps", None)
    metrics = tuple(name for k in METRICS for name in (k, k + "_iqr"))
    save(out / "summary.csv", summary.values(),
         KEYS + ("expected", "ok", "restart", "limit", "n") + metrics + RATIOS)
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
