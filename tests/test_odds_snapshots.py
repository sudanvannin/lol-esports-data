from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd

from src.ml.fair_odds import compare_two_way_market
from src.ml.odds_snapshots import (
    build_edge_board,
    import_odds_snapshot_csv,
    load_snapshot_table,
)


def _workspace_dir() -> Path:
    base_dir = Path("data/test_runs/odds_snapshots") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


class _DummyScorer:
    run_id = "robust_run_test"
    snapshot_id = "snapshot_test"
    model_name = "robust_ensemble"

    def score_match(
        self,
        *,
        team1: str,
        team2: str,
        match_time: str,
        league_code: str,
        split_name: str,
        patch_version: str,
        best_of: int,
        playoffs: bool,
        team1_odds: float | None = None,
        team2_odds: float | None = None,
    ):
        del match_time, league_code, split_name, patch_version, best_of, playoffs
        team1_prob = 0.57
        team2_prob = 0.43
        return SimpleNamespace(
            team1_name=team1,
            team2_name=team2,
            team1_key=team1.lower().replace(" ", "_"),
            team2_key=team2.lower().replace(" ", "_"),
            team1_win_prob=team1_prob,
            team2_win_prob=team2_prob,
            team1_fair_odds=1.0 / team1_prob,
            team2_fair_odds=1.0 / team2_prob,
            market_comparison=compare_two_way_market(
                team1_model_prob=team1_prob,
                team2_model_prob=team2_prob,
                team1_odds=float(team1_odds),
                team2_odds=float(team2_odds),
            ),
            model_name=self.model_name,
            run_id=self.run_id,
            snapshot_id=self.snapshot_id,
            warnings=[],
        )


def test_import_odds_snapshot_csv_persists_raw_normalized_and_scored(monkeypatch):
    workdir = _workspace_dir()
    csv_path = workdir / "odds.csv"
    raw_path = workdir / "raw.parquet"
    normalized_path = workdir / "norm.parquet"
    scored_path = workdir / "scored.parquet"

    pd.DataFrame(
        [
            {
                "captured_at": "2026-03-23T12:00:00Z",
                "match_time": "2026-03-24T15:00:00Z",
                "league": "First Stand",
                "team1": "Bilibili Gaming",
                "team2": "BNK FEARX",
                "team1_odds": 1.91,
                "team2_odds": 2.02,
                "bookmaker": "Bet365",
            }
        ]
    ).to_csv(csv_path, index=False)

    monkeypatch.setattr(
        "src.ml.odds_snapshots.build_winner_scorer",
        lambda **kwargs: _DummyScorer(),
    )

    payload = import_odds_snapshot_csv(
        csv_path,
        source_name="unit_test",
        raw_path=raw_path,
        normalized_path=normalized_path,
        scored_path=scored_path,
        min_edge=0.0,
        min_ev=0.0,
        min_kelly=0.0,
    )

    raw_df = load_snapshot_table(raw_path)
    normalized_df = load_snapshot_table(normalized_path)
    scored_df = load_snapshot_table(scored_path)

    assert payload["rows_imported"] == 1
    assert payload["rows_normalized"] == 1
    assert payload["rows_scored"] == 1
    assert payload["recommendations"] == 1
    assert len(raw_df) == 1
    assert len(normalized_df) == 1
    assert len(scored_df) == 1
    assert normalized_df.at[0, "league_code"] == "FST"
    assert scored_df.at[0, "model_run_id"] == "robust_run_test"


def test_build_edge_board_keeps_latest_snapshot_per_match_and_bookmaker():
    scored_df = pd.DataFrame(
        [
            {
                "captured_at": "2026-03-23T12:00:00Z",
                "match_time": "2026-03-24T15:00:00Z",
                "league_code": "FST",
                "team1_name": "Bilibili Gaming",
                "team2_name": "BNK FEARX",
                "bookmaker": "Bet365",
                "recommend_bet": True,
                "recommended_selection": "Bilibili Gaming",
                "recommended_ev_pct": 6.0,
                "recommended_edge_pct": 4.5,
            },
            {
                "captured_at": "2026-03-23T12:10:00Z",
                "match_time": "2026-03-24T15:00:00Z",
                "league_code": "FST",
                "team1_name": "Bilibili Gaming",
                "team2_name": "BNK FEARX",
                "bookmaker": "Bet365",
                "recommend_bet": True,
                "recommended_selection": "BNK FEARX",
                "recommended_ev_pct": 8.0,
                "recommended_edge_pct": 5.0,
            },
            {
                "captured_at": "2026-03-23T12:05:00Z",
                "match_time": "2026-03-24T15:00:00Z",
                "league_code": "FST",
                "team1_name": "Bilibili Gaming",
                "team2_name": "BNK FEARX",
                "bookmaker": "Pinnacle",
                "recommend_bet": True,
                "recommended_selection": "Bilibili Gaming",
                "recommended_ev_pct": 7.0,
                "recommended_edge_pct": 4.8,
            },
        ]
    )

    board = build_edge_board(scored_df, recommended_only=True)

    assert len(board) == 2
    assert sorted(board["bookmaker"].tolist()) == ["Bet365", "Pinnacle"]
    bet365_row = board.loc[board["bookmaker"] == "Bet365"].iloc[0]
    assert bet365_row["recommended_selection"] == "BNK FEARX"
