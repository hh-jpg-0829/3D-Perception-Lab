"""Verify the scoring-side distinction between measured, corrupted and recovered rows."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


spec = importlib.util.spec_from_file_location(
    "v4_geometry_benchmark", Path(__file__).resolve().parents[1]/"scripts"/"v4_geometry_benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_injected_removed_and_filled_have_separate_denominators():
    clean = np.array([[0,0,0,1], [10,0,0,1], [20,0,0,1]], dtype=np.float32)
    pair = SimpleNamespace(source_index=np.array([0,2,-1]), changed_indices=np.array([1]),
                           added_indices=np.array([2]), deleted_indices=np.array([1]))
    recovered = SimpleNamespace(input_index=np.array([0,-1]), points=clean[[0,1]])
    scores = benchmark.score_provenance(clean, pair, recovered, 0.2)
    assert scores["original_observed_retention"] == 0.5
    assert scores["injected_rejection"] == scores["changed_row_rejection"] == 1
    assert scores["removed_row_fill_recall"] == 1
    assert scores["generated_by_method"] == 1


def test_absent_denominators_are_missing_and_nearby_existing_point_is_not_a_fill():
    raw = np.zeros((2, 4), np.float32)
    empty = np.empty(0, np.int64)
    pair = SimpleNamespace(source_index=np.array([0]), changed_indices=empty,
                           added_indices=empty, deleted_indices=np.array([1]))
    recovered = SimpleNamespace(input_index=np.array([0]), points=raw[:1])
    scores = benchmark.score_provenance(raw,pair,recovered,0.2)
    assert scores["injected_rejection"] is None
    assert scores["changed_row_rejection"] is None
    assert scores["removed_row_fill_recall"] == 0
