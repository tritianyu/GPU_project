#!/usr/bin/env python3
"""Verify Cap64 supports, numerical fits and layout reuse before benchmarking."""
import argparse
import csv
import subprocess
from pathlib import Path

from compare import compare, load


LOSS = ["loss", "--pmax", "64", "--qmax", "32", "--bw", "1000000", "--bn", "1000000"]
# A zero numerical budget must not suppress the delayed static mask.
METHODS = {"one": ["one"], "static": ["cap64"], "delay": ["cap64", "--delay", "--bw", "0", "--bn", "0"],
           "dynamic": LOSS, "immediate": LOSS + ["--immediate"]}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def same(a, b, suffix):
    print(f"Compare {a.name} and {b.name} ({suffix})")
    check(compare(load(a.with_suffix(suffix)), load(b.with_suffix(suffix)), 1e-8, 1e-8),
          f"Numerical mismatch between {a.name} and {b.name}")


def supports(one):
    # Each one-hop column lists the reduced variables of the closed
    # neighborhood. The Jacobian has the same symmetric structural pattern.
    # Two sparse unions give the two-hop columns and their touched rows.
    tiles = rows(one.with_suffix(".tiles.csv"))
    n = sum(int(t["d"]) for t in tiles)
    graph = [set() for _ in range(n)]
    for i, j in load(one.with_suffix(".inverse.csv")):
        graph[int(j)].add(int(i))
    check(all(i in g and all(i in graph[k] for k in g) for i, g in enumerate(graph)),
          "Invalid one-hop support")
    base, full, positive, oversized = {}, set(), set(), 0
    j = 0
    for t in tiles:
        bus, d = t["bus"], int(t["d"])
        first = graph[j]
        second = set().union(*(graph[i] for i in first))
        third = set().union(*(graph[i] for i in second))
        oversized += int(len(second) > 64 or len(first) > 32)
        if len(second) > len(first) and len(second) <= 32 and len(third) <= 64:
            full.add(bus)
            if float(t["loss1"]) > 0:
                positive.add(bus)
        for col in range(j, j + d):
            check(graph[col] == first, f"Different one-hop supports at bus {bus}")
            base[col] = (bus, first, second)
        j += d
    check(full, "Fixture has no eligible expansions")

    def pattern(mask):
        return {(str(row), str(col)) for col, (bus, first, second) in base.items()
                for row in (second if bus in mask else first)}

    return full, positive, oversized, pattern, len(tiles)


def run(args, case, device, method, mode):
    prefix = args.out / f"{case}_{device}_{method}_{mode}"
    cmd = [str(args.bin.resolve()), "--case", f"data/{case}.m", "--backend", device,
           "--method", *METHODS[method], "--mode", mode, "--profile", "--limit", "1000",
           "--out", str(args.out), "--tag", prefix.name]
    log = prefix.with_suffix(".log")
    print(f"Running {prefix.name}", flush=True)
    with log.open("w") as stream:
        status = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
    check(status == 0, f"{prefix.name} exited with {status}. See {log}")
    trial, = rows(prefix.with_suffix(".csv"))
    check(trial["status"] == "ok", f"Unsuccessful trial {prefix.name}")
    if mode == "solve":
        check(int(trial["newton"]) >= 2 and float(trial["final_mismatch"]) <= 1e-8,
              f"Expected a converged multi-step solve for {prefix.name}")
    return prefix


def verify(args, case, device):
    # The larger fixture exercises actual oversize tasks without a full solve.
    large = case == "case1354pegase"
    if not large and device == "cpu":
        run(args, case, device, "static", "switch")
    methods = ["one", "static"] if large else list(METHODS)
    one = run(args, case, device, "one", "fit")
    full, positive, oversized, pattern, nbus = supports(one)
    if large:
        check(oversized > 0, "Expected oversize one-hop tasks on case1354pegase")
    result = {}
    for mode in (["fit"] if large else ["fit", "solve"]):
        for method in methods:
            if mode == "solve" and method == "one":
                continue
            prefix = one if method == "one" else run(args, case, device, method, mode)
            steps = rows(prefix.with_suffix(".steps.csv"))
            delayed = method in ("delay", "dynamic")
            static = method in ("static", "delay")
            mask = full if static else positive
            check(len(steps) == 1 if mode == "fit" else len(steps) >= 2, prefix.name)
            for k, s in enumerate(steps):
                label = f"{prefix.name} step {k}"
                chosen = set() if method == "one" or (delayed and k == 0) else mask
                layouts = int(k == 0) + int(delayed and k == 1) + int(method == "immediate" and k == 0)
                check(int(s["k"]) == k and s["valid"] == "1", label)
                check(int(s["layouts"]) == layouts, f"{label} layout count")
                check(int(s["oversize"]) == oversized * (1 + int(method == "immediate" and k == 0)),
                      f"{label} oversize count")
                if device == "gpu":
                    check(int(s["fallback"]) >= int(s["oversize"]), f"{label} missing CPU fallback")
                    batches = 1 + int(method == "immediate" and k == 0)
                    check(int(s["fallback"]) < batches * nbus,
                          f"{label} all QR tasks went to the CPU")
                    if s["fallback"] != s["oversize"]:
                        print(f"{label} extra numerical fallbacks: {int(s['fallback'])-int(s['oversize'])}")
                check(int(s["selected"]) == len(chosen) and int(s["nnz"]) == len(pattern(chosen)),
                      f"{label} unexpected support size")
                if static:
                    check(float(s["select_ms"]) == 0, f"{label} unexpected numerical selection")
                if mode == "solve":
                    check(float(s["linear_rel"]) <= float(s["eta"]), f"{label} residual")
                    history = list(map(float, s["cycle_residuals"].split()))
                    check(len(history) == int(s["cycles"]) and history and
                          history[-1] == float(s["linear_rel"]), f"{label} cycle residuals")
            tiles = rows(prefix.with_suffix(".tiles.csv"))
            check({t["bus"] for t in tiles if int(t["selected"])} == chosen, f"{label} mask")
            check(load(prefix.with_suffix(".inverse.csv")).keys() == pattern(chosen), f"{label} CSR")
            result[method, mode] = prefix
    if not large:
        for method in ("delay", "dynamic"):
            same(result["one", "fit"], result[method, "fit"], ".inverse.csv")
        if full == positive:
            same(result["static", "fit"], result["immediate", "fit"], ".inverse.csv")
            for a, b in (("static", "immediate"), ("delay", "dynamic")):
                same(result[a, "solve"], result[b, "solve"], ".state.csv")
                same(result[a, "solve"], result[b, "solve"], ".inverse.csv")
        else:
            print(f"{case} has zero-loss eligible buses. Dynamic and static masks differ.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        check(not any(args.out.iterdir()), f"Choose an empty directory for {args.out}")
        for case in ("case118", "case300", "case1354pegase"):
            cpu = verify(args, case, "cpu")
            if not args.cpu_only:
                gpu = verify(args, case, "gpu")
                for key in cpu:
                    if key[0] in ("static", "delay", "one"):
                        same(cpu[key], gpu[key], ".state.csv" if key[1] == "solve" else ".inverse.csv")
        print("PASS Cap64 checks")
    except (ValueError, KeyError, OSError, csv.Error) as error:
        parser.exit(1, f"FAIL Cap64 checks: {error}\n")
