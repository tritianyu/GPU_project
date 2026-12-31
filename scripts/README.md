# Running the comparison

Run these commands from the repository root on the server after building
`build/pfbench`. Each suite creates a fresh directory. Omitting its second
argument uses `runs/<suite>-<UTC timestamp>`. Start with a numerical check
and a short, unprofiled pilot.

```bash
bash scripts/run.sh validate runs/check
bash scripts/run.sh smoke runs/smoke
CASES="case118 case300" REPS=1 WARMUP=0 METHODS="gain ilu klu" bash scripts/run.sh main runs/pilot
```

Inspect `failures.csv` and the per-trial logs first. In particular, verify
that the intended KLU, CUDA and OpenMP components were built. A smoke run
can expose a convergence failure even when the numerical checks pass.
Use the two profile exports in the smoke run to compare the CPU and GPU
one-hop fits on the same initial Jacobian.

```bash
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_fit_r1.inverse.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_fit_r1.tiles.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_mixed_fit_r1.tiles.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_mixed_fit_r1.inverse.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_solve_r1.state.csv
```

The brace expansions above need Bash. Only compare final states after both
solves converge. Angles are in radians and are compared modulo a full turn.
The comparator checks the structural index sets and integer decisions
exactly, then checks each floating-point difference against
`atol + rtol * max(abs(x), abs(y))`. The two tolerances default to
`1e-8` and can be set with `--atol` and `--rtol`. A changed selection
may reflect a near tie. Inspect the two score columns before drawing a
conclusion. A converged residual alone cannot distinguish multiple roots.

## Suites

| Suite | Coverage | Default cases | Timed repetitions / warm-ups |
|---|---|---|---|
| `validate` | CPU local consistency, PV-to-PQ map rebuild, small oracle solve | 118, 300 | 1 / 0 |
| `smoke` | CPU and GPU first fit with diagnostics, then a full solve | 118 | 1 / 0 |
| `shapes` | Sizes at both radii, one-hop fit and loss excluded by each cap | all six | 1 / 0 |
| `main` | End-to-end reference and SPAI solvers | all six | 11 / 3 |
| `ablations` | Caps, one budget at a time, delay, GPU schedule, QR, row products | all six | 11 / 3 |
| `sensitivity` | Main comparisons under tighter or adaptive forcing and supplied voltages, one change at a time | all six | 11 / 3 |
| `profile` | Instrumented fits, initial linear systems and full solves with GPU controls | 118, 1354 | 1 / 1 |
| `scaling` | CPU fit with 1, 2, 4 and 8 threads | 1354, 9241 | 11 / 3 |

The main suite pairs sequential C++ and CUDA for `one`, `two`, `cost`,
`loss`, `gain` and the exploratory `mapped` ordering. It includes CPU KLU,
both orderings of ILU(0) on each backend, and GPU controls `none`,
`jacobi` and `block`. A full two-hop fit can be expensive at high-degree
buses. Confirm memory headroom on one case before a long batch. The main
suite defaults to 20 variants per case, or 1,320 solver invocations. Each
invocation is a separate process with its own warm-ups and one timed run.
Warm-ups are excluded from the timing distribution. Each repetition
shuffles all case and variant combinations without replacement.

```bash
PLAN_ONLY=1 bash scripts/run.sh main runs/preview
bash scripts/run.sh shapes runs/shapes
bash scripts/run.sh main runs/main
CASES="case1354pegase" bash scripts/run.sh ablations runs/ablation1354
CASES="case118" REPS=3 bash scripts/run.sh profile runs/profile118
THREADS="1 2 4" bash scripts/run.sh scaling runs/scaling
```

Use `PLAN_ONLY=1` to write the randomized manifest without launching a
solver. Override `BIN`, `SEED` (default 2026), `REPS` and `WARMUP` as
needed. `CASES` takes space-separated file stems in `data/`. `BACKENDS`
and `METHODS` filter the variants available in each suite. Set
`BACKENDS=cpu` for a CPU-only pilot. Reserve enough physical CPU cores for
the largest `THREADS` value and keep 1 as a reference. The runner requests
single-threaded BLAS and records environment details on a best-effort basis.
Keep the build log, toolkit versions and job allocation with the CSVs.

## Reading the outputs

The runner records `plan.csv` before the first launch, `exits.csv` as trials
finish and a log per trial. Solver failures do not interrupt the remaining
schedule. A missing output file makes the runner exit with an error after
the schedule finishes. Python 3.8+ with the standard library regenerates
both summary files automatically when available. Run
`python3 scripts/summarize.py runs/main` to rebuild them later, including
after a scheduler interruption.

* `failures.csv` lists missing runs, unsuccessful solves, malformed records,
  abnormal exits and solves exceeding the final mismatch tolerance of
  `1e-8`. Review failures before comparing timings.
* `summary.csv` gives the expected and successful counts per variant.
  Each metric is the median across all planned repetitions, with
  `_iqr` giving the inclusive 75th minus 25th percentile. A single
  observation has no IQR. Partial groups retain their counts only.
  `per_apply_ms` divides each trial's cumulative application time by its
  application count before aggregation. Unmeasured metrics stay empty.
* `S_alg` divides the matched sequential median by the GPU median for the
  same SPAI variant. `R_solver` uses the fastest successful reference median
  among the included CPU KLU and ILU(0) orderings with matching start and
  forcing policy. The chosen reference is recorded. Keep all three CPU
  controls for the report. Both ratios exclude zero-step solves. Check the
  final states before reporting either ratio.
* For scaling, `S_a`, `efficiency` and `cost_ms` use the CPU numerical
  `fit_ms` field at one and at the requested number of threads. The profiled
  `device_fit_ms` is separate. Use unprofiled `solve` rows for end-to-end
  comparisons and the `*.steps.csv` files for the step-by-step analysis.
