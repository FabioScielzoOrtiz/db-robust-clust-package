# Speedup benchmark: vectorised assignment in Fast and q-Fold k-medoids

Compares two versions of the code on simulated mixed-type data:

| | `robust_mixed_dist` | `db_robust_clust` |
|---|---|---|
| old | 0.2.0 | 0.1.16 |
| new | 0.2.1 | 0.1.17 |

It answers two questions:

1. Do both versions give the same results? Labels, medoids, predictions for new data, robust covariance matrix and geometric variabilities are compared with exact equality.
2. How much faster is the new version?

The algorithms are the same in both versions. What changes is that the distances to the medoids are vectorised (all units and medoids at once, with matrix operations, instead of one pair at a time), that the robust covariance matrix is estimated once instead of twice, and that each robust variance is computed once per variable. Version 0.1.17 also returns the labels as plain integers, so the type of the labels differs from the old version while their values do not. The full change is in `packages/code_changes.diff`.

## How to run it

You need Python 3.11 and access to PyPI. From this folder:

```
python run_all.py
```

On Windows, if several versions of Python are installed: `py -3.11 run_all.py`.

This creates two virtual environments (`env_old`, `env_new`), installs the pinned versions of `requirements.txt` and the wheels in `packages/`, and writes everything to `results/new_run/`. It takes about 15 minutes. Options:

- `--output results/another_name`: choose the output folder. Existing results are never overwritten.
- `--jobs 3`: time three seeds at once. It is faster, but the timings are noisier.

To run one step by hand, see the usage line at the top of each script.

## Contents

| File | What it does |
|---|---|
| `run_all.py` | Runs everything, in order |
| `1_equivalence_fit.py` | 123 configurations × 2 algorithms = 246 fits (n = 1,200) with one version |
| `2_equivalence_compare.py` | Compares the fits of both versions, exactly |
| `3_timing.py` | Times one version for one seed |
| `4_timing_summary.py` | Medians, ranges and speedups |
| `packages/` | Wheels of both versions, and the code changes |
| `results/original_2026-12-24/` | First run, with a draft of the new version (same computations, labels not yet converted to plain integers) |
| `results/rerun_2026-12-24/` | Second run, from scratch, with `run_all.py` and the final code |

In each results folder: `equivalence.csv` (one row per comparison), `timings.jsonl` (one line per fit, in seconds), `summary.csv` and, for the rerun, `environment.json`. In `timings.jsonl`, `total` is the time of `fit`, `assign` the time assigning units to medoids, `cov` the time estimating the robust covariance matrix, and `h` a hash of labels and medoids.

## Design

- **Equivalence.** Robust G-Gower with 12 seeds in 5 scenarios (clean, outliers, unbalanced groups, both, and rounded values that force ties), 12 variants of the metric, sampling weights, and 9 simple metrics. The seeds are fixed in the script.
- **Timing.** k = 4 Gaussian groups; p − 4 quantitative variables with 5% of outliers, 2 binary and 2 multi-class. Robust G-Gower (trimmed, α = 0.05). Fast: 10% subsample. q-Fold: 5 folds, 30% subsample in each. PAM from the `kmedoids` package. Five seeds (1 to 5) per scenario, one thread per fit, and a small warm-up fit that is not recorded.

## Results

**Equivalence:** 246 of 246 comparisons identical, in both runs.

**Time:** median of five simulated datasets, in seconds. The speedup is the median, with the range, of the five ratios.

| Algorithm | n | p | Old | New | Speedup | Speedup in the rerun |
|---|---|---|---|---|---|---|
| Fast | 10,000 | 8 | 3.82 | 0.13 | 26.8 (24.2–28.8) | 40.4 (28.8–52.2) |
| Fast | 50,000 | 8 | 23.2 | 4.4 | 4.8 (4.1–7.1) | 7.0 (6.3–8.5) |
| Fast | 10,000 | 50 | 20.7 | 1.1 | 18.0 (9.9–22.0) | 19.4 (12.8–28.1) |
| q-Fold | 10,000 | 8 | 3.55 | 0.31 | 10.9 (10.0–14.2) | 17.7 (10.2–19.1) |
| q-Fold | 50,000 | 8 | 25.3 | 8.3 | 3.0 (2.6–3.4) | 3.6 (3.2–5.0) |
| q-Fold | 10,000 | 50 | 33 | 4.9 | 6.1 (3.7–8.5) | 7.2 (5.4–10.3) |

Old and New are the median times of the first run. All timings are in `results/`.

All 30 pairs of timed fits also gave identical labels and medoids. The hashes of the first run and the rerun also match in all 60 fits.

Machine, both runs: Linux virtual machine, Intel Xeon at 2.30 GHz, 4 cores, 15 GB of RAM, Python 3.11.18. The first run timed the fits one after another; the rerun timed three seeds at once.

## How to read these results

- They are exploratory: five simulated datasets per scenario, one machine, and k = 4.
- The order of complexity does not change. For large n, the time moves to the subsample (distance matrix and PAM), so the speedup is smaller.
- Absolute times depend on the machine. The ratios are more stable, but they vary too.
- On another operating system or processor, the last decimals, and so the hashes, may differ from the stored ones. What must hold is that old and new agree within the same machine.
- `simple_gower` is still computed one pair at a time, so it does not benefit from the vectorised computation.
