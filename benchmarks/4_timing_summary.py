"""Summarise timings.jsonl: medians, range and speedup per scenario.

Usage: python 4_timing_summary.py timings.jsonl summary.csv
Standard library only. Exits with code 1 if labels or medoids differ between versions.
"""
import csv
import json
import sys
from statistics import mean, median


def main(source, target):
    with open(source, encoding="utf-8") as f:
        R = [json.loads(line) for line in f if line.strip()]
    rows, all_equal = [], True
    for n, p, alg in sorted({(r["n"], r["p"], r["alg"]) for r in R}):
        v = {ver: {r["seed"]: r for r in R if (r["n"], r["p"], r["alg"], r["ver"]) == (n, p, alg, ver)}
             for ver in ("old", "new")}
        o, w = v["old"], v["new"]
        assert set(o) == set(w), "some replicates are missing for one version"
        s = sorted(o)
        ratio = [o[i]["total"] / w[i]["total"] for i in s]
        equal = sum(o[i]["h"] == w[i]["h"] for i in s)
        all_equal &= equal == len(s)
        row = dict(algorithm=alg, n=n, p=p, replicates=len(s))
        for key, name in (("total", "total"), ("assign", "assignment"), ("cov", "robust_cov")):
            row[f"{name}_old_s"] = round(median(o[i][key] for i in s), 4)
            row[f"{name}_new_s"] = round(median(w[i][key] for i in s), 4)
        row.update(speedup_median=round(median(ratio), 2), speedup_min=round(min(ratio), 2),
                    speedup_max=round(max(ratio), 2), identical_results=f"{equal}/{len(s)}",
                    mean_ari=round(mean(o[i]["ari"] for i in s), 3))
        rows.append(row)
        print(f"{alg:5} n={n:<6} p={p:<3} {row['total_old_s']:8.3f} s -> {row['total_new_s']:7.3f} s   "
              f"x{row['speedup_median']} [{row['speedup_min']}-{row['speedup_max']}]   "
              f"identical {equal}/{len(s)}")
    with open(target, "w", newline="", encoding="utf-8") as f:
        c = csv.DictWriter(f, fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)
    return all_equal


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
