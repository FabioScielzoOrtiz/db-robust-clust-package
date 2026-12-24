"""Time Fast and q-Fold k-medoids with the installed version of the packages.

Usage: python 3_timing.py old|new seed   (one JSON line per fit, times in seconds)
"""
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import robust_mixed_dist.quantitative as quantitative
from kmedoids import KMedoids
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

import db_robust_clust.models as models

warnings.filterwarnings("ignore")
T = dict(assign=0.0, cov=0.0)


def track(obj, name, key):
    """Add to T[key] the time of every call to obj.name."""
    f = getattr(obj, name)

    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        T[key] += time.perf_counter() - t
        return r

    setattr(obj, name, g)


track(models.SampleDistClustering, "predict", "assign")  # assignment to the medoids
track(quantitative, "R_robust", "cov")                    # robust covariance matrix


def simulate(n, p, k, seed):
    """p - 4 quantitative (5% outliers), 2 binary and 2 multi-class (4 categories) variables."""
    p1 = p - 4
    r = np.random.default_rng(seed)
    X, y = make_blobs(n_samples=n, n_features=p, cluster_std=3, centers=k, random_state=seed)
    X[:, p1:p1 + 2] = X[:, p1:p1 + 2] > np.median(X[:, p1:p1 + 2], axis=0)
    for j in (p1 + 2, p1 + 3):
        X[:, j] = np.digitize(X[:, j], np.quantile(X[:, j], [0.25, 0.5, 0.75]))
    i = r.choice(n, n // 20, False)
    X[i, :p1] += r.uniform(-40, 40, (len(i), p1))
    return X, y, p1


def measure(alg, n, p, k, seed):
    X, y, p1 = simulate(n, p, k, seed)
    metric = dict(metric="ggower", p1=p1, p2=2, p3=2, d1="robust_mahalanobis", d2="jaccard", d3="hamming",
                   robust_method="trimmed", alpha=0.05, random_state=seed)
    km = KMedoids(n_clusters=k, metric="precomputed", method="pam", init="build", max_iter=100, random_state=seed)
    if alg == "fast":
        m = models.SampleDistClustering(km, frac_sample_size=0.1, **metric)
    else:
        m = models.FoldSampleDistClustering(km, n_splits=5, frac_sample_size=0.3, meta_frac_sample_size=1, **metric)
    T.update(assign=0.0, cov=0.0)
    t = time.perf_counter()
    m.fit(X)
    t = time.perf_counter() - t
    digest = hashlib.md5(np.asarray(m.labels_, np.int64).tobytes()
                         + np.asarray(m.medoid_vectors_, float).tobytes()).hexdigest()
    return dict(alg=alg, n=n, p=p, seed=seed, total=t, **T, ari=adjusted_rand_score(y, m.labels_), h=digest)


if __name__ == "__main__":
    ver, seed = sys.argv[1], int(sys.argv[2])
    for alg in ("fast", "qfold"):  # warm-up, not recorded
        measure(alg, 2000, 8, 4, 0)
    for n, p in ((10000, 8), (50000, 8), (10000, 50)):
        for alg in ("fast", "qfold"):
            print(json.dumps(dict(ver=ver, **measure(alg, n, p, 4, seed))), flush=True)
