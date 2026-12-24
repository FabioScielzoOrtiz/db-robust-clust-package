"""Fit Fast and q-Fold k-medoids on 123 small configurations (n = 1200) and save the results.

Usage: python 1_equivalence_fit.py output.pkl
Run once with each version of the packages; 2_equivalence_compare.py compares the two outputs.
"""
import pickle
import sys
import warnings

import numpy as np
from kmedoids import KMedoids

from db_robust_clust.models import FoldSampleDistClustering, SampleDistClustering

warnings.filterwarnings("ignore")


def simulate(n, p1, p2, p3, k, seed, outliers, imbalance, integers):
    """Mixed-type data: p1 correlated quantitative, p2 binary and p3 multi-class variables."""
    r = np.random.default_rng(seed)
    w = np.arange(1, k + 1) ** 2.0 if imbalance else np.ones(k)
    y = r.choice(k, n, p=w / w.sum())
    centres = r.uniform(-4, 4, (k, p1 + p2 + p3))
    X = centres[y] + r.normal(0, 2, (n, p1 + p2 + p3))
    A = np.eye(p1) + 0.4 * r.normal(size=(p1, p1))
    X[:, :p1] = X[:, :p1] @ A
    if outliers:
        i = r.choice(n, int(outliers * n), False)
        X[i, :p1] += r.uniform(-40, 40, (len(i), p1))
    if integers:  # rounded values, to force ties between distances
        X[:, :p1] = np.round(X[:, :p1] / 2)
    X[:, p1:p1 + p2] = X[:, p1:p1 + p2] > 0
    X[:, p1 + p2:] = np.digitize(X[:, p1 + p2:], [-3, 0, 3])
    return X, r


def configurations():
    """List of (metric, seed, outliers, imbalance, integers, weighted)."""
    base = dict(metric="ggower", p1=4, p2=3, p3=2, d1="robust_mahalanobis", d2="jaccard", d3="hamming")
    C = []
    # Robust G-Gower: 12 seeds times 5 scenarios
    for s in range(12):
        for out, imb, ent in ((0, 0, 0), (0.05, 0, 0), (0, 1, 0), (0.1, 1, 0), (0, 0, 1)):
            C.append((base, s, out, imb, ent, False))
    # Variants of the metric
    variants = [
        dict(robust_method="MAD"), dict(robust_method="winsorized"), dict(d2="sokal"),
        dict(d1="mahalanobis"), dict(d1="euclidean"), dict(d1="minkowski", q=3), dict(d1="canberra"),
        dict(p1=[2, 2]), dict(p1=[2, 2], d1=["robust_mahalanobis", "euclidean"]),
        dict(metric="relms"), dict(p2=0), dict(p3=0),
    ]
    for v in variants:
        for s in range(3):
            C.append(({**base, **v}, 100 + s, 0.05, 1, 0, False))
        C.append(({**base, **v}, 200, 0, 0, 1, False))
    # With sampling weights
    for s in range(6):
        C.append((base, 300 + s, 0.05, 1, 0, True))
    # Simple metrics
    for m in ("euclidean", "minkowski", "canberra", "mahalanobis", "robust_mahalanobis",
              "jaccard", "sokal", "hamming", "simple_gower"):
        c = dict(metric=m, p1=4, p2=3, p3=2)
        if m in ("minkowski", "simple_gower"):
            c["q"] = 2
        C.append((c, 400, 0.05, 0, 0, False))
    return C


def fit_one(cls, extra, c, s, k, X, Xn, w):
    km = KMedoids(n_clusters=k, metric="precomputed", method="pam", init="build", max_iter=100, random_state=0)
    try:
        m = cls(km, random_state=s, **extra, **c)
        m.fit(X, weights=w)
        b = m if cls is SampleDistClustering else m.meta_model_
        return dict(labels=np.asarray(m.labels_), types=str(np.asarray(m.labels_).dtype),
                    med=np.asarray(m.medoid_vectors_), pred=np.asarray(m.predict(Xn)),
                    S=b.S_estimation_, gv=b.geom_vars_)
    except Exception as e:  # stored, so that the comparison reports it
        return dict(err=type(e).__name__ + ": " + str(e)[:80])


def main(output):
    res = []
    for c, s, out, imb, ent, weighted in configurations():
        p1 = sum(c["p1"]) if isinstance(c["p1"], list) else c["p1"]
        n, k = 1200, 3 + s % 3
        X, r = simulate(n, p1, c["p2"], c["p3"], k, s, out, imb, ent)
        Xn, _ = simulate(400, p1, c["p2"], c["p3"], k, s + 999, out, imb, ent)
        if c["metric"] in ("jaccard", "sokal", "hamming"):
            cols = slice(p1, p1 + (c["p2"] if c["metric"] != "hamming" else 5))
            X, Xn = X[:, cols], Xn[:, cols]
        w = r.uniform(0.2, 5, n) if weighted else None
        for cls, extra in (
            (SampleDistClustering, dict(frac_sample_size=0.2)),
            (FoldSampleDistClustering, dict(frac_sample_size=0.4, n_splits=4, meta_frac_sample_size=1)),
        ):
            res.append((cls.__name__, c, s, out, imb, ent, weighted, fit_one(cls, extra, c, s, k, X, Xn, w)))
    with open(output, "wb") as f:
        pickle.dump(res, f)
    print(len(res), "fits saved to", output)


if __name__ == "__main__":
    main(sys.argv[1])
