"""Test experiment utilities."""

import os
import subprocess

import aeon
import pytest
from aeon.classification import DummyClassifier
from aeon.classification.compose import ClassifierEnsemble
from aeon.classification.shapelet_based import ShapeletTransformClassifier
from aeon.classification.sklearn import RotationForestClassifier

from tsml_eval.datasets._loaders import load_minimal_chinatown
from tsml_eval.testing.testing_utils import _TEST_OUTPUT_PATH
from tsml_eval.utils.experiments import (
    _aeon_version_string,
    _results_present,
    estimator_attributes_to_file,
    timing_benchmark,
)


@pytest.mark.parametrize("split", ["BOTH", "TRAIN", "TEST", None, "invalid"])
def test_results_present_split_inputs(split):
    """Test _results_present function with valid and invalid split inputs."""
    if split == "invalid":
        with pytest.raises(ValueError, match="Unknown split value"):
            _results_present(
                "test_output",
                "test",
                "test",
                split=split,
            )
    else:
        assert not _results_present(
            "test_output",
            "test",
            "test",
            split=split,
        )


def test_timing_benchmark_invalid_input():
    """Test timing_benchmark function with invalid input."""
    with pytest.raises(ValueError):
        timing_benchmark(random_state="invalid")


def test_estimator_attributes_to_file():
    """Test writing estimator attributes to file."""
    estimator = ShapeletTransformClassifier(
        n_shapelet_samples=50,
        estimator=RotationForestClassifier(n_estimators=2),
    )
    X, y = load_minimal_chinatown()
    estimator.fit(X, y)

    test_dir = _TEST_OUTPUT_PATH + "/attribute_writing/"
    estimator_attributes_to_file(estimator, test_dir)

    assert os.path.exists(test_dir + "ShapeletTransformClassifier.txt")
    assert os.path.exists(test_dir + "estimator/estimator.txt")
    assert os.path.exists(test_dir + "estimator_/estimator_.txt")
    assert os.path.exists(test_dir + "estimator_/_base_estimator/_base_estimator.txt")
    assert os.path.exists(test_dir + "estimator_/estimators__0/estimators__0.txt")


def test_max_depth():
    """Test writing estimator attributes to file max depth parameter."""
    estimator = ShapeletTransformClassifier(
        n_shapelet_samples=50,
        estimator=RotationForestClassifier(n_estimators=2),
    )
    X, y = load_minimal_chinatown()
    estimator.fit(X, y)

    test_dir = _TEST_OUTPUT_PATH + "/attribute_writing_max_depth/"
    estimator_attributes_to_file(estimator, test_dir, max_depth=1)

    assert os.path.exists(test_dir + "ShapeletTransformClassifier.txt")
    assert os.path.exists(test_dir + "estimator/estimator.txt")
    assert os.path.exists(test_dir + "estimator_/estimator_.txt")
    assert not os.path.exists(
        test_dir + "estimator_/_base_estimator/_base_estimator.txt"
    )
    assert not os.path.exists(test_dir + "estimator_/estimators__0/estimators__0.txt")


@pytest.mark.parametrize("max_list_shape", [0, 1, 2])
def test_max_list_shape(max_list_shape):
    """Test writing estimator attributes to file max list shape parameter."""
    # classifiers is a list of estimators, ensemble_ is a list of (name, estimator)
    estimator = ClassifierEnsemble(classifiers=[DummyClassifier(), DummyClassifier()])
    X, y = load_minimal_chinatown()
    estimator.fit(X, y)

    test_dir = (
        _TEST_OUTPUT_PATH + f"/attribute_writing_max_list_shape_{max_list_shape}/"
    )
    estimator_attributes_to_file(estimator, test_dir, max_list_shape=max_list_shape)

    assert os.path.exists(test_dir + "ClassifierEnsemble.txt")
    assert os.path.exists(test_dir + "classifiers_0/classifiers_0.txt") == (
        max_list_shape >= 1
    )
    assert os.path.exists(test_dir + "ensemble__0_1/ensemble__0_1.txt") == (
        max_list_shape >= 2
    )


def test_aeon_version_string_release_and_vcs(monkeypatch):
    """Test _aeon_version_string for released wheel and PEP 610 VCS install."""
    _aeon_version_string.cache_clear()
    monkeypatch.setattr(aeon, "__version__", "1.7.0")
    monkeypatch.setattr(aeon, "__file__", "/nonexistent/site-packages/aeon/__init__.py")
    monkeypatch.setattr(
        "tsml_eval.utils.experiments._direct_url_info", lambda _: (None, None)
    )
    assert _aeon_version_string() == "1.7.0"

    _aeon_version_string.cache_clear()
    monkeypatch.setattr(
        "tsml_eval.utils.experiments._direct_url_info",
        lambda _: ("abcdef123456", None),
    )
    # the commit belongs to the installed aeon, not to one before it on PYTHONPATH
    assert _aeon_version_string() == "1.7.0"

    _aeon_version_string.cache_clear()
    monkeypatch.setattr(
        "tsml_eval.utils.experiments._is_installed_aeon", lambda _: True
    )
    assert _aeon_version_string() == "1.7.0 (commit abcdef123456)"
    _aeon_version_string.cache_clear()


def test_aeon_version_string_git_checkout(monkeypatch, tmp_path):
    """Test _aeon_version_string appends commit on untagged or dirty git checkouts."""
    repo = tmp_path / "aeon_repo"
    pkg = repo / "aeon"
    pkg.mkdir(parents=True)
    init_py = pkg / "__init__.py"
    init_py.write_text('__version__ = "1.7.0"\n', encoding="utf-8")

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("add", ".")
    git("commit", "-m", "release")
    git("tag", "v1.7.0")
    sha_tag = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], text=True
    ).strip()

    monkeypatch.setattr(aeon, "__version__", "1.7.0")
    monkeypatch.setattr(aeon, "__file__", str(init_py))
    monkeypatch.setattr(
        "tsml_eval.utils.experiments._direct_url_info", lambda _: (None, None)
    )

    # Clean exact release tag -> plain version
    _aeon_version_string.cache_clear()
    assert _aeon_version_string() == "1.7.0"

    # Dirty release tag -> commit with -dirty
    init_py.write_text('__version__ = "1.7.0"\n# local edit\n', encoding="utf-8")
    _aeon_version_string.cache_clear()
    assert _aeon_version_string() == f"1.7.0 (commit {sha_tag}-dirty)"

    # New commit past release tag (even with unbumped __version__) -> commit SHA
    git("add", ".")
    git("commit", "-m", "dev change")
    sha_dev = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], text=True
    ).strip()
    _aeon_version_string.cache_clear()
    assert _aeon_version_string() == f"1.7.0 (commit {sha_dev})"
    _aeon_version_string.cache_clear()


def test_aeon_version_string_ignores_other_editable_install(monkeypatch, tmp_path):
    """Test the commit of an editable install is not given to another aeon."""
    installed = tmp_path / "installed"
    (installed / ".git").mkdir(parents=True)
    used = tmp_path / "used" / "aeon" / "__init__.py"
    used.parent.mkdir(parents=True)
    used.write_text('__version__ = "1.7.0"\n', encoding="utf-8")
    monkeypatch.setattr(aeon, "__version__", "1.7.0")
    monkeypatch.setattr(aeon, "__file__", str(used))
    monkeypatch.setattr(
        "tsml_eval.utils.experiments._direct_url_info", lambda _: (None, installed)
    )
    monkeypatch.setattr(
        "tsml_eval.utils.experiments._git_output", lambda *args: "0123456789ab"
    )
    _aeon_version_string.cache_clear()
    assert _aeon_version_string() == "1.7.0"
    _aeon_version_string.cache_clear()
