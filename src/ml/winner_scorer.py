"""Winner-model scorer resolution for serving and bookmaker workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .fair_odds import DEFAULT_LATEST_RUN_POINTER, PrematchFairOddsScorer
from .fair_odds_robust import PrematchRobustScorer
from .model_registry import (
    DEFAULT_MODEL_REGISTRY_PATH,
    resolve_active_winner_model_entry,
)


def infer_winner_model_type(
    *,
    model_type: str | None = None,
    run_pointer: str | Path | None = None,
    run_dir: str | Path | None = None,
) -> str:
    """Infer the winner model type from explicit inputs."""
    if model_type:
        return str(model_type).strip().lower()
    if run_dir is not None:
        return "robust"
    if run_pointer is not None:
        pointer_text = str(run_pointer).replace("\\", "/").lower()
        if "prematch_robust" in pointer_text:
            return "robust"
    return "baseline"


def build_winner_scorer(
    *,
    model_type: str | None = None,
    run_pointer: str | Path | None = None,
    run_dir: str | Path | None = None,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> Any:
    """Build the active winner-model scorer."""
    resolved_model_type = model_type
    resolved_run_pointer = run_pointer
    resolved_run_dir = run_dir

    if (
        resolved_model_type is None
        and resolved_run_pointer is None
        and resolved_run_dir is None
    ):
        active_entry = resolve_active_winner_model_entry(registry_path)
        resolved_model_type = str(active_entry["model_type"])
        resolved_run_pointer = active_entry.get("run_pointer")
        resolved_run_dir = active_entry.get("run_dir")

    resolved_model_type = infer_winner_model_type(
        model_type=resolved_model_type,
        run_pointer=resolved_run_pointer,
        run_dir=resolved_run_dir,
    )

    if resolved_model_type == "baseline":
        return PrematchFairOddsScorer(
            run_pointer=(
                Path(resolved_run_pointer)
                if resolved_run_pointer is not None
                else DEFAULT_LATEST_RUN_POINTER
            )
        )

    if resolved_model_type == "robust":
        return PrematchRobustScorer(
            run_dir=Path(resolved_run_dir) if resolved_run_dir is not None else None,
            run_pointer=(
                Path(resolved_run_pointer) if resolved_run_pointer is not None else None
            ),
        )

    raise ValueError(f"Unsupported winner model type: {resolved_model_type}")
