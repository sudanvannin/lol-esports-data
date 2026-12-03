"""
Robust fair odds scorer using the ensemble model.

Extends PrematchFairOddsScorer to use the calibrated ensemble from
prematch_robust instead of a single model.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.fair_odds import (
    MarketOddsComparison,
    PrematchFairOddsScorer,
    _probability_to_fair_odds,
    _serialize_timestamp,
    compare_two_way_market,
)

logger = logging.getLogger(__name__)


@dataclass
class RobustFairOddsQuote:
    """Extended fair odds quote with ensemble information."""

    # Base fields
    run_id: str
    snapshot_id: str
    model_name: str
    model_path: str
    feature_version: str
    history_source: str
    series_key: str
    match_time: str
    league_code: str
    split_name: str
    patch_version: str
    best_of: int
    playoffs: bool
    season_year: int
    team1_key: str
    team1_name: str
    team2_key: str
    team2_name: str

    # Ensemble probability
    team1_win_prob: float
    team2_win_prob: float
    team1_fair_odds: float
    team2_fair_odds: float

    # Ensemble extras
    individual_model_probs: dict[str, float] = field(default_factory=dict)
    model_disagreement_score: float = 0.0
    calibration_method: str = "ensemble"
    ensemble_weights: dict[str, float] = field(default_factory=dict)

    # Context
    team1_core_series_count: int = 0
    team2_core_series_count: int = 0
    team1_latest_core_series_at: str | None = None
    team2_latest_core_series_at: str | None = None
    team1_latest_fact_series_at: str | None = None
    team2_latest_fact_series_at: str | None = None

    # Warnings and market comparison
    warnings: list[str] = field(default_factory=list)
    market_comparison: MarketOddsComparison | None = None


class PrematchRobustScorer(PrematchFairOddsScorer):
    """Fair odds scorer using the robust ensemble model."""

    def __init__(
        self,
        run_dir: Path | str | None = None,
        run_pointer: Path | str | None = None,
        snapshot_dir: Path | str | None = None,
    ):
        """
        Initialize the robust scorer.

        Parameters
        ----------
        run_dir : path to the robust model run directory
                  (e.g. data/models/prematch_robust/20260321T184500Z).
                  If None, resolves from latest_run.json.
        snapshot_dir : path to the Gold snapshot directory.
                       If None, resolves from latest_snapshot.json.
        """
        resolved_run_dir = self._resolve_run_dir(run_dir=run_dir, run_pointer=run_pointer)

        # Load ensemble config
        ensemble_config_path = resolved_run_dir / "models" / "ensemble_config.json"
        if not ensemble_config_path.exists():
            raise FileNotFoundError(f"ensemble_config.json not found at {ensemble_config_path}")
        self.ensemble_config = json.loads(ensemble_config_path.read_text(encoding="utf-8"))
        self.ensemble_weights = self.ensemble_config["weights"]
        self.ensemble_method = str(
            self.ensemble_config.get("ensemble_method", "weighted_average")
        )
        self.stacking_feature_names = list(
            self.ensemble_config.get("stacking_feature_names") or []
        )

        # Load metrics
        metrics_path = resolved_run_dir / "metrics.json"
        self.run_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.robust_run_id = self.run_metrics["run_id"]

        # Load all calibrated models
        self.calibrated_models: dict[str, Any] = {}
        models_dir = resolved_run_dir / "models"
        for model_name in self.ensemble_config["model_names"]:
            model_path = models_dir / f"{model_name}.pkl"
            if model_path.exists():
                with open(model_path, "rb") as f:
                    self.calibrated_models[model_name] = pickle.load(f)
                logger.info("Loaded calibrated model: %s", model_name)

        if not self.calibrated_models:
            raise ValueError("No calibrated models found in run directory")

        first_model_name = list(self.calibrated_models.keys())[0]
        first_model = self.calibrated_models[first_model_name]

        # Read used features
        features_used_path = resolved_run_dir / "features_used.txt"
        if features_used_path.exists():
            self._robust_feature_columns = (
                features_used_path.read_text(encoding="utf-8").strip().split("\n")
            )
        else:
            self._robust_feature_columns = None

        self.stacking_model = self._load_stacking_model(models_dir=models_dir)

        super().__init__(
            run_id=self.robust_run_id,
            output_dir=resolved_run_dir,
            metrics_payload=self.run_metrics,
            model_name=first_model_name,
            model_path=models_dir / f"{first_model_name}.pkl",
            model=first_model,
            snapshot_dir=Path(snapshot_dir) if snapshot_dir is not None else None,
        )

        self.model_path = models_dir
        self.model_name = "robust_ensemble"
        self.run_id = self.robust_run_id
        if self._robust_feature_columns:
            self.feature_columns = list(self._robust_feature_columns)

    @staticmethod
    def _resolve_run_dir(
        *,
        run_dir: Path | str | None,
        run_pointer: Path | str | None,
    ) -> Path:
        if run_dir is not None:
            return Path(run_dir)

        resolved_run_pointer = (
            Path(run_pointer)
            if run_pointer is not None
            else Path("data/models/prematch_robust/latest_run.json")
        )
        if not resolved_run_pointer.exists():
            raise FileNotFoundError(
                f"No robust run pointer found at {resolved_run_pointer}. Train a robust model first."
            )
        pointer = json.loads(resolved_run_pointer.read_text(encoding="utf-8"))
        return Path(pointer["output_dir"])

    def _load_stacking_model(
        self,
        *,
        models_dir: Path,
    ) -> Any | None:
        stacking_model_path = self.ensemble_config.get("stacking_model_path")
        if stacking_model_path:
            resolved = Path(stacking_model_path)
            if not resolved.is_absolute() and not resolved.exists():
                resolved = models_dir / resolved.name
        else:
            resolved = models_dir / "stacking_meta.pkl"

        if self.ensemble_method != "stacking":
            return None
        if not resolved.exists():
            raise FileNotFoundError(
                f"stacking_meta.pkl not found for stacking ensemble at {resolved}"
            )
        with open(resolved, "rb") as file_obj:
            return pickle.load(file_obj)

    def _build_stacking_frame(
        self,
        *,
        individual_probs: dict[str, float],
        feature_row: dict[str, Any],
    ) -> pd.DataFrame:
        feature_names = self.stacking_feature_names or (
            [f"prob_{name}" for name in self.ensemble_config["model_names"]] + ["elo_diff"]
        )
        values: list[float] = []
        for feature_name in feature_names:
            if feature_name.startswith("prob_"):
                model_name = feature_name[5:]
                if model_name not in individual_probs:
                    raise ValueError(
                        f"Stacking feature expects model probability '{model_name}'"
                    )
                values.append(float(individual_probs[model_name]))
                continue
            raw_value = feature_row.get(feature_name, 0.0)
            if raw_value is None or pd.isna(raw_value):
                raw_value = 0.0
            values.append(float(raw_value))
        return pd.DataFrame([values], columns=feature_names)

    def _predict_ensemble_probability(
        self,
        *,
        individual_probs: dict[str, float],
        feature_row: dict[str, Any],
    ) -> tuple[float, str]:
        if self.ensemble_method == "stacking":
            if self.stacking_model is None:
                raise ValueError("Stacking ensemble selected but stacking model is unavailable")
            stacking_frame = self._build_stacking_frame(
                individual_probs=individual_probs,
                feature_row=feature_row,
            )
            probability = float(self.stacking_model.predict_proba(stacking_frame)[0, 1])
            return probability, "stacking_meta_learner"

        probability = sum(
            self.ensemble_weights[name] * prob
            for name, prob in individual_probs.items()
            if name in self.ensemble_weights
        )
        return float(probability), "weighted_average"

    def score_match(
        self,
        team1: str,
        team2: str,
        match_time: str,
        league_code: str,
        split_name: str,
        patch_version: str,
        best_of: int = 5,
        playoffs: bool = False,
        team1_odds: float | None = None,
        team2_odds: float | None = None,
    ) -> RobustFairOddsQuote:
        """Score a match using the ensemble of calibrated models."""
        event_time = pd.Timestamp(match_time)
        if event_time.tzinfo is None:
            event_time = event_time.tz_localize("UTC")
        else:
            event_time = event_time.tz_convert("UTC")

        team1_key, team1_name = self.resolve_team(team1)
        team2_key, team2_name = self.resolve_team(team2)

        feature_row, warnings, metadata = self._build_feature_row(
            event_time=event_time,
            team1_key=team1_key,
            team1_name=team1_name,
            team2_key=team2_key,
            team2_name=team2_name,
            league_code=league_code,
            split_name=split_name,
            patch_version=patch_version,
            best_of=best_of,
            playoffs=playoffs,
        )

        scoring_frame = pd.DataFrame(
            [{column: feature_row.get(column) for column in self.feature_columns}]
        )

        # Get predictions from each calibrated model
        individual_probs: dict[str, float] = {}
        for model_name, calibrated_model in self.calibrated_models.items():
            prob = float(calibrated_model.predict_proba(scoring_frame)[0, 1])
            individual_probs[model_name] = prob

        team1_win_prob, calibration_method = self._predict_ensemble_probability(
            individual_probs=individual_probs,
            feature_row=feature_row,
        )
        team2_win_prob = 1.0 - team1_win_prob

        # Model disagreement
        probs_array = np.array(list(individual_probs.values()))
        model_disagreement = float(np.std(probs_array))

        market_comparison = None
        if team1_odds is not None and team2_odds is not None:
            market_comparison = compare_two_way_market(
                team1_model_prob=team1_win_prob,
                team2_model_prob=team2_win_prob,
                team1_odds=float(team1_odds),
                team2_odds=float(team2_odds),
            )

        return RobustFairOddsQuote(
            run_id=self.run_id,
            snapshot_id=self.snapshot_id,
            model_name="robust_ensemble",
            model_path=str(self.model_path),
            feature_version=self.feature_version,
            history_source="model_core_global + fact_series_local_roster_draft",
            series_key=str(feature_row["series_key"]),
            match_time=event_time.isoformat(),
            league_code=league_code,
            split_name=split_name,
            patch_version=patch_version,
            best_of=int(best_of),
            playoffs=bool(playoffs),
            season_year=int(event_time.year),
            team1_key=team1_key,
            team1_name=team1_name,
            team2_key=team2_key,
            team2_name=team2_name,
            team1_win_prob=team1_win_prob,
            team2_win_prob=team2_win_prob,
            team1_fair_odds=_probability_to_fair_odds(team1_win_prob),
            team2_fair_odds=_probability_to_fair_odds(team2_win_prob),
            individual_model_probs=individual_probs,
            model_disagreement_score=model_disagreement,
            calibration_method=calibration_method,
            ensemble_weights=self.ensemble_weights,
            team1_core_series_count=int(metadata["team1_core_series_count"]),
            team2_core_series_count=int(metadata["team2_core_series_count"]),
            team1_latest_core_series_at=_serialize_timestamp(metadata["team1_latest_core_series_at"]),
            team2_latest_core_series_at=_serialize_timestamp(metadata["team2_latest_core_series_at"]),
            team1_latest_fact_series_at=_serialize_timestamp(metadata["team1_latest_fact_series_at"]),
            team2_latest_fact_series_at=_serialize_timestamp(metadata["team2_latest_fact_series_at"]),
            warnings=warnings,
            market_comparison=market_comparison,
        )
