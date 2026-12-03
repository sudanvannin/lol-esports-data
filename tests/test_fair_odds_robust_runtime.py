from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ml.fair_odds_robust import PrematchRobustScorer


class _DummyCalibratedModel:
    def __init__(self, probability: float):
        self.probability = float(probability)

    def predict_proba(self, frame):
        del frame
        return np.array([[1.0 - self.probability, self.probability]])


class _DummyStackingModel:
    def __init__(self, probability: float):
        self.probability = float(probability)
        self.last_frame = None

    def predict_proba(self, frame):
        self.last_frame = frame.copy()
        return np.array([[1.0 - self.probability, self.probability]])


def _build_runtime_scorer() -> PrematchRobustScorer:
    scorer = PrematchRobustScorer.__new__(PrematchRobustScorer)
    scorer.run_id = "robust_run_1"
    scorer.snapshot_id = "snapshot_1"
    scorer.model_name = "robust_ensemble"
    scorer.model_path = Path("data/models/prematch_robust/run/models")
    scorer.feature_version = "prematch_v3_advanced"
    scorer.feature_columns = ["feature_a", "elo_diff"]
    scorer.ensemble_config = {"model_names": ["model_a", "model_b"]}
    scorer.ensemble_weights = {"model_a": 0.25, "model_b": 0.75}
    scorer.calibrated_models = {
        "model_a": _DummyCalibratedModel(0.40),
        "model_b": _DummyCalibratedModel(0.60),
    }
    scorer.resolve_team = lambda team: (team.lower().replace(" ", "_"), team)
    scorer._build_feature_row = lambda **kwargs: (
        {
            "series_key": "manual::team_a::team_b::20260323T120000Z",
            "feature_a": 1.0,
            "elo_diff": 12.0,
        },
        ["warning"],
        {
            "team1_core_series_count": 10,
            "team2_core_series_count": 8,
            "team1_latest_core_series_at": None,
            "team2_latest_core_series_at": None,
            "team1_latest_fact_series_at": None,
            "team2_latest_fact_series_at": None,
        },
    )
    return scorer


def test_robust_scorer_uses_weighted_average_path():
    scorer = _build_runtime_scorer()
    scorer.ensemble_method = "weighted_average"
    scorer.stacking_feature_names = []
    scorer.stacking_model = None

    quote = scorer.score_match(
        team1="Team A",
        team2="Team B",
        match_time="2026-03-23T12:00:00Z",
        league_code="FST",
        split_name="FST",
        patch_version="26.05",
        best_of=5,
        playoffs=False,
    )

    assert quote.team1_win_prob == pytest.approx(0.55)
    assert quote.team2_win_prob == pytest.approx(0.45)
    assert quote.calibration_method == "weighted_average"
    assert quote.individual_model_probs == {
        "model_a": pytest.approx(0.40),
        "model_b": pytest.approx(0.60),
    }


def test_robust_scorer_uses_stacking_meta_model():
    scorer = _build_runtime_scorer()
    stacking_model = _DummyStackingModel(0.67)
    scorer.ensemble_method = "stacking"
    scorer.stacking_feature_names = ["prob_model_a", "prob_model_b", "elo_diff"]
    scorer.stacking_model = stacking_model

    quote = scorer.score_match(
        team1="Team A",
        team2="Team B",
        match_time="2026-03-23T12:00:00Z",
        league_code="FST",
        split_name="FST",
        patch_version="26.05",
        best_of=5,
        playoffs=False,
    )

    assert quote.team1_win_prob == pytest.approx(0.67)
    assert quote.calibration_method == "stacking_meta_learner"
    assert list(stacking_model.last_frame.columns) == [
        "prob_model_a",
        "prob_model_b",
        "elo_diff",
    ]
    assert stacking_model.last_frame.iloc[0].tolist() == pytest.approx([0.40, 0.60, 12.0])
