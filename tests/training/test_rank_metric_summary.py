"""Tests for rank metric summary aggregation."""

from __future__ import annotations

from training.rank_metric_summary import append_rank_metric_summaries


def test_append_rank_metric_summaries_adds_mean_median_max():
    metrics = {
        "erank_mod_a": 2.0,
        "erank_mod_b": 4.0,
        "nrank_mod_a": 1.5,
        "nrank_mod_b": 2.5,
        "srank_mod_a": 3.0,
        "srank_mod_b": 5.0,
    }
    out = append_rank_metric_summaries(metrics)
    assert out["erank_mean"] == 3.0
    assert out["erank_median"] == 3.0
    assert out["erank_max"] == 4.0
    assert out["nrank_mean"] == 2.0
    assert out["srank_max"] == 5.0
