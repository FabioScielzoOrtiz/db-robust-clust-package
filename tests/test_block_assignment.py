"""
The vectorised assignment must give the same distances and labels as the point-to-point functions.
Run with: python -m pytest tests
"""
import numpy as np
import pytest
from kmedoids import KMedoids

from db_robust_clust.models import SampleDistClustering, FoldSampleDistClustering

P2, P3 = 3, 2


def make_data(n, p1, seed):
    """Mixed data with 3 groups and 5% of outliers in the quantitative variables."""
    rng = np.random.default_rng(seed)
    p = p1 + P2 + P3
    centers = rng.uniform(-4, 4, (3, p))
    X = centers[rng.integers(0, 3, n)] + rng.normal(0, 2, (n, p))
    outliers = rng.choice(n, n // 20, replace=False)
    X[outliers, :p1] += rng.uniform(-40, 40, (len(outliers), p1))
    X[:, p1:p1 + P2] = X[:, p1:p1 + P2] > 0
    X[:, p1 + P2:] = np.digitize(X[:, p1 + P2:], [-3, 0, 3])
    return X


def base_method():
    return KMedoids(n_clusters=3, metric='precomputed', method='pam', init='build', random_state=0)


def point_to_point(model, X):
    return np.array([[model._compute_point_dist(x, m) for m in model.medoid_vectors_] for x in X])


CONFIGS = [
    dict(p1=4, d1='robust_mahalanobis', d2='jaccard', robust_method='trimmed'),
    dict(p1=4, d1='robust_mahalanobis', d2='jaccard', robust_method='MAD'),
    dict(p1=4, d1='robust_mahalanobis', d2='sokal', robust_method='winsorized'),
    dict(p1=4, d1='mahalanobis', d2='sokal'),
    dict(p1=4, d1='euclidean', d2='jaccard'),
    dict(p1=4, d1='minkowski', d2='jaccard', q=3),
    dict(p1=4, d1='canberra', d2='jaccard'),
    dict(p1=4, d1='robust_mahalanobis', d2='jaccard_sqrt', d3='hamming_sqrt'),
    dict(p1=4, d1='robust_mahalanobis', d2='sokal_michener'),
    dict(p1=4, d1='robust_mahalanobis', d2='sokal_michener_sqrt', d3='hamming_sqrt'),
    dict(p1=[2, 2], d1=['robust_mahalanobis', 'euclidean'], d2='jaccard'),
]


@pytest.mark.parametrize('config', CONFIGS)
def test_same_distances_and_labels(config):
    X = make_data(400, 4, seed=1)
    X_new = make_data(200, 4, seed=2)
    model = SampleDistClustering(
        base_method(), metric='ggower', frac_sample_size=0.4, p2=P2, p3=P3, **{'d3': 'hamming', **config}
    ).fit(X)

    D = point_to_point(model, X_new)
    np.testing.assert_allclose(model._compute_dist_to_medoids(X_new), D, rtol=1e-10, atol=1e-12)

    labels = [model.medoids_idx_labels_[i] for i in model.medoid_indices_]
    np.testing.assert_array_equal(model.predict(X_new), [labels[j] for j in D.argmin(axis=1)])


@pytest.mark.parametrize('metric', ['euclidean', 'minkowski', 'canberra', 'mahalanobis', 'robust_mahalanobis'])
def test_quantitative_metrics(metric):
    X = make_data(400, 4, seed=3)[:, :4]
    model = SampleDistClustering(base_method(), metric=metric, frac_sample_size=0.4, q=2).fit(X)
    np.testing.assert_allclose(model._compute_dist_to_medoids(X), point_to_point(model, X), rtol=1e-10, atol=1e-12)


def test_qfold_labels_every_unit():
    X = make_data(600, 4, seed=4)
    model = FoldSampleDistClustering(
        base_method(), metric='ggower', n_splits=4, frac_sample_size=0.4, meta_frac_sample_size=1,
        p1=4, p2=P2, p3=P3, d1='robust_mahalanobis', d2='jaccard', d3='hamming'
    ).fit(X)
    assert len(model.labels_) == len(X)
    assert (model.labels_ >= 0).all()


def test_labels_are_plain_integers():
    X = make_data(400, 4, seed=5)
    model = SampleDistClustering(base_method(), frac_sample_size=0.3, metric='ggower', p1=4, p2=P2, p3=P3,
                                 d1='robust_mahalanobis', d2='jaccard', d3='hamming')
    model.fit(X)
    assert model.labels_.dtype == int
    assert model.predict(X).dtype == int
