from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from src.ml.model_registry import (
    activate_winner_model_entry,
    load_model_registry,
    resolve_active_winner_model_entry,
    upsert_winner_model_entry,
)
from src.ml.winner_scorer import build_winner_scorer, infer_winner_model_type


def _workspace_registry_path() -> Path:
    base_dir = Path("data/test_runs/model_registry_runtime") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / "model_registry.json"


def test_load_model_registry_returns_default_payload_without_writing():
    registry_path = _workspace_registry_path()

    payload = load_model_registry(registry_path)

    assert registry_path.exists() is False
    assert payload["winner_model"]["active_entry"] == "baseline_latest"
    assert "robust_latest" in payload["winner_model"]["entries"]


def test_activate_and_upsert_winner_model_entry():
    registry_path = _workspace_registry_path()

    entry = upsert_winner_model_entry(
        entry_name="robust_candidate",
        model_type="robust",
        run_dir="data/models/prematch_robust/20260322T012455Z",
        notes="candidate robust run",
        registry_path=registry_path,
    )
    active = activate_winner_model_entry(
        "robust_candidate",
        registry_path=registry_path,
    )
    resolved = resolve_active_winner_model_entry(registry_path)

    assert registry_path.exists() is True
    assert entry["entry_name"] == "robust_candidate"
    assert active["active"] is True
    assert resolved["entry_name"] == "robust_candidate"
    assert resolved["model_type"] == "robust"


def test_build_winner_scorer_uses_registry_active_entry(monkeypatch):
    registry_path = _workspace_registry_path()
    upsert_winner_model_entry(
        entry_name="robust_candidate",
        model_type="robust",
        run_dir="data/models/prematch_robust/20260322T012455Z",
        registry_path=registry_path,
        set_active=True,
    )

    calls: dict[str, Path | None] = {}

    class DummyBaseline:
        def __init__(self, run_pointer: Path):
            calls["baseline"] = Path(run_pointer)

    class DummyRobust:
        def __init__(self, run_dir=None, run_pointer=None):
            calls["robust_run_dir"] = Path(run_dir) if run_dir is not None else None
            calls["robust_run_pointer"] = (
                Path(run_pointer) if run_pointer is not None else None
            )

    monkeypatch.setattr("src.ml.winner_scorer.PrematchFairOddsScorer", DummyBaseline)
    monkeypatch.setattr("src.ml.winner_scorer.PrematchRobustScorer", DummyRobust)

    scorer = build_winner_scorer(registry_path=registry_path)

    assert isinstance(scorer, DummyRobust)
    assert calls["robust_run_dir"] == Path("data/models/prematch_robust/20260322T012455Z")
    assert calls["robust_run_pointer"] is None


def test_infer_winner_model_type_detects_robust_pointer():
    assert (
        infer_winner_model_type(
            run_pointer="data/models/prematch_robust/latest_run.json"
        )
        == "robust"
    )
