# `db-robust-clust`

In the era of big data, data scientists are trying to solve real-world problems using multivariate
and heterogeneous datasets, i.e., datasets where for each unit multiple variables of different
nature are observed. Clustering may be a challenging problem when data are of mixed-type and
present an underlying correlation structure and outlying units.

In the paper ***Grané, A., Scielzo-Ortiz, F.: New distance-based robust clustering algorithms for large mixed-type data. Advances in Data Analysis and Classification 20(3), 923–963 (2026). https://doi.org/10.1007/s11634-026-00701-9***, new efficient robust clustering algorithms able to deal with large mixed-type data are developed and implemented in a **new Python package**, called `db-robust-clust`, hosted in the official Python Package Index (PyPI), the standard repository of packages for the Python programming language:: https://pypi.org/project/db_robust_clust/. 

Their performance is analyzed in rather complex mixed-type datasets,
both synthetic and real, where a wide variety of scenarios is considered regarding
size, the proportion of outlying units, the underlying correlation structure, and the
cluster pattern. The simulation study comprises four computational experiments
conducted on datasets of sizes ranging from 35k to 1M, in which the accuracy and
efficiency of the new proposals are tested and compared to those of existing clus-
tering alternatives. In addition, the goodness and computing time of the methods
under evaluation are tested on real datasets of varying sizes and patterns. MDS is
used to visualize clustering results.

## Installation

```
pip install db-robust-clust
```

This also installs `robust-mixed-dist` and `kmedoids`, which provides the base clustering method: `from kmedoids import KMedoids`. Tested with Python 3.10, 3.11 and 3.12, on Windows and Linux.

## Changes in version 0.1.19

- New options `d2='jaccard_sqrt'`, `d2='sokal_michener'`, `d2='sokal_michener_sqrt'` and `d3='hamming_sqrt'`. The `_sqrt` options use $\sqrt{1-s}$, which is a Euclidean distance, instead of $1-s$. See the README of `robust-mixed-dist` for the definitions. The existing options do not change, so previous results are reproduced.
- Requires `robust-mixed-dist>=0.2.2`.

## Changes in version 0.1.18

- Dependencies: `kmedoids` and `scikit-learn` are now installed with the package, and `scikit-learn-extra` is no longer required, since the package does not import it. This allows the installation on Windows with Python 3.11 without a compiler. To use `KMedoids` from `sklearn_extra` as the base method, install `scikit-learn-extra` separately; its version 0.3.1 fails to import with scikit-learn 1.10.
- The code does not change.

## Changes in version 0.1.17

- `labels_` and `predict()` now return plain integer arrays (`int`) in `SampleDistClustering` and `FoldSampleDistClustering`. Backends such as `kmedoids` return `uint64` labels, which made `np.bincount(model.labels_)` fail.
- Faster `fit()` and `predict()`: the distances to the medoids are vectorised, that is, computed all at once with matrix operations instead of one pair at a time, and the robust covariance matrix is estimated only once. The algorithms do not change. `simple_gower` is still computed one pair at a time.
- Requires `robust-mixed-dist>=0.2.1`.
- README: updated reference to the published article (ADAC, 2026).
