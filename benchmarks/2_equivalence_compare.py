"""Compare, with exact equality, the outputs of 1_equivalence_fit.py for the two versions.

The type of the labels is reported but not required to match: from 0.1.17 on they are plain integers.

Usage: python 2_equivalence_compare.py old.pkl new.pkl result.csv
Exits with code 1 if any comparison differs.
"""
import csv
import pickle
import sys

import numpy as np

FIELDS = ["labels", "label_dtype", "medoids", "predictions", "robust_cov", "geom_variabilities"]
KEYS = ["labels", "types", "med", "pred", "S", "gv"]


def equal(x, y):
    if x is None or y is None:
        return x is y
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(equal(i, j) for i, j in zip(x, y))
    return bool(np.array_equal(x, y))


def main(old, new, output):
    with open(old, "rb") as f, open(new, "rb") as g:
        a, b = pickle.load(f), pickle.load(g)
    assert len(a) == len(b), "different number of fits"
    rows, good, failed = [], 0, 0
    for u, v in zip(a, b):
        assert u[:-1] == v[:-1], "the configurations do not match"
        o, n = u[-1], v[-1]
        if "err" in o or "err" in n:
            failed += 1
            r = dict.fromkeys(FIELDS, "")
            ok = False  # a failed fit does not count as checked
        else:
            r = {c: equal(o[k], n[k]) for c, k in zip(FIELDS, KEYS)}
            ok = all(v for c, v in r.items() if c != "label_dtype")
        good += ok
        metric = " ".join(f"{k}={x}" for k, x in u[1].items())
        rows.append(dict(algorithm=u[0], metric=metric, seed=u[2], outliers=u[3], imbalance=u[4],
                          integers=u[5], weighted=u[6], **r, identical=ok,
                          error_old=o.get("err", ""), error_new=n.get("err", "")))
    with open(output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Identical: {good} of {len(rows)} (failed fits: {failed})")
    return good == len(rows)


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:4]) else 1)
