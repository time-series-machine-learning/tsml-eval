"""Checks for the split-zero PCA sampling controls."""

import numpy as np
import pytest
from aeon.classification.sklearn import RotationForestClassifier
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._case_rotation_forest import (
    CaseRotationForestClassifier,
    MatchedRotationForestClassifier,
    SourceRotationForestClassifier,
    _include_sources,
)
from tsml_eval._wip.shapelet_transform._quality_study import ROTF_ARMS


def test_direct_and_matched():
    X = np.arange(120).reshape(30, 4)
    y = np.repeat(np.arange(3), [2, 9, 19])
    split = [X[y == i] for i in range(3)]
    group = np.array([3, 1, 3])
    direct = CaseRotationForestClassifier()
    rows = np.random.RandomState(12).choice(len(y), 15, replace=False)
    assert_array_equal(
        direct._sample_group_cases(X, None, group, np.random.RandomState(12)),
        X[rows][:, group],
    )
    original = RotationForestClassifier()
    matched = MatchedRotationForestClassifier()
    original.n_classes_ = matched.n_classes_ = 3
    original._is_classifier = matched._is_classifier = True
    rng = np.random.RandomState(3)
    alt = np.random.RandomState(3)
    other = np.random.RandomState(12)
    sizes = set()
    for _ in range(60):
        old = original._sample_group_cases(X, split, group, rng)
        new = matched._sample_group_cases(X, (split, other), group, alt)
        sizes.add(len(old))
        if len(old) == 1:
            rng.random_sample((10, 3))
            assert len(new) == 11
        else:
            assert len(old) == len(new)
        assert len(np.unique(new[: len(old), 0])) == len(old)
        assert rng.randint(1000000) == alt.randint(1000000)
    assert 1 in sizes and len(sizes) > 3


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_source_coverage(n):
    y = np.repeat(np.arange(4), [6, 2, 1, 1])
    rows = np.arange(n)
    required = np.array([0, 2, 3, 3])
    members = {i: np.flatnonzero(y == i) for i in range(4)}
    selected = _include_sources(rows, y, required, members, np.random.RandomState(6))
    assert len(selected) == len(np.unique(selected)) == max(n, 3)
    assert set(required) <= set(y[selected])
    assert len(set(selected) - set(rows)) == len(set(required) - set(y[rows]))


@pytest.mark.parametrize("classes", [2, 10])
def test_paired_forests(classes):
    y = np.arange(30) % classes
    X = np.random.default_rng(3).integers(0, 2, size=(30, 14)).astype(float)
    X[:, [0, 4]] = 1
    labels = np.arange(14) % classes
    params = dict(n_estimators=12, random_state=4, n_jobs=1)
    original = RotationForestClassifier(**params).fit(X, y)
    matched = MatchedRotationForestClassifier(**params).fit(X, y)
    plain = CaseRotationForestClassifier(**params).fit(X, y)
    source = SourceRotationForestClassifier(**params).fit(X, y, feature_classes=labels)
    for ref, new in [(original, matched), (plain, source)]:
        assert_array_equal(ref._groups, new._groups)
        assert [t.random_state for t in ref.estimators_] == [
            t.random_state for t in new.estimators_
        ]
        assert new.predict_proba(X).shape == (len(y), classes)
    with pytest.raises(ValueError, match="source class"):
        source.fit(X, y, feature_classes=labels[1:])


def test_dictionary_pairing():
    X = np.random.default_rng(7).normal(size=(30, 1, 32))
    y = np.arange(30) % 10
    hashes = set()
    for name in ("STC-Rank-BinaryF", *ROTF_ARMS):
        prob, info = compare.evaluate(
            name, X, y, X[:3], seed=0, draws=121, trees=3, stc_steps=True
        )
        assert prob.shape == (3, 10)
        assert ("pca_sampling" in info) == (name in ROTF_ARMS)
        hashes.add((info["dictionary_sha256"], info["thresholds_sha256"]))
    assert len(hashes) == 1
