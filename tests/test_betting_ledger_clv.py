"""Tests for CLV-aware settlement and Kelly columns in the betting ledger."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from src.ml.betting_ledger import (
    append_bet,
    load_betting_ledger,
    settle_bet_with_closing,
    summarize_betting_ledger,
)


def _workspace_ledger_path() -> Path:
    base_dir = Path("data/test_runs/betting_ledger")
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{uuid4().hex}.parquet"


def test_create_bet_record_stores_kelly_fraction_when_provided():
    ledger_path = _workspace_ledger_path()
    record = append_bet(
        ledger_path=ledger_path,
        match_time="2026-03-16T13:00:00Z",
        league_code="FST",
        team1_name="Bilibili Gaming",
        team2_name="BNK FEARX",
        market="moneyline",
        selection="Bilibili Gaming",
        odds=1.91,
        fair_odds=1.71,
        stake=10.0,
        kelly_fraction=0.08,
    )
    assert pytest.approx(float(record["kelly_fraction"]), rel=1e-6) == 0.08
    ledger_df = load_betting_ledger(ledger_path)
    assert "kelly_fraction" in ledger_df.columns
    assert "stake_kelly_pct" in ledger_df.columns
    assert "closing_odds" in ledger_df.columns
    assert "clv_edge_pct" in ledger_df.columns


def test_settle_bet_with_closing_records_positive_clv_when_beat_close():
    ledger_path = _workspace_ledger_path()
    record = append_bet(
        ledger_path=ledger_path,
        match_time="2026-03-16T13:00:00Z",
        league_code="FST",
        team1_name="Bilibili Gaming",
        team2_name="BNK FEARX",
        market="moneyline",
        selection="Bilibili Gaming",
        odds=1.91,
        fair_odds=1.71,
        stake=10.0,
    )

    settled = settle_bet_with_closing(
        record["bet_id"],
        "win",
        closing_odds=1.80,
        ledger_path=ledger_path,
    )
    assert settled["status"] == "settled"
    assert settled["result"] == "win"
    assert pytest.approx(float(settled["closing_odds"]), rel=1e-6) == 1.80
    assert pytest.approx(float(settled["closing_implied_prob"]), rel=1e-6) == 1.0 / 1.80
    assert float(settled["clv_edge_pct"]) > 0.0
    assert pytest.approx(float(settled["clv_edge_pct"]), rel=1e-6) == (1.91 - 1.80) / 1.80 * 100.0


def test_settle_bet_with_closing_rejects_invalid_closing_odds():
    ledger_path = _workspace_ledger_path()
    record = append_bet(
        ledger_path=ledger_path,
        match_time="2026-03-16T13:00:00Z",
        league_code="FST",
        team1_name="Bilibili Gaming",
        team2_name="BNK FEARX",
        market="moneyline",
        selection="Bilibili Gaming",
        odds=1.91,
        fair_odds=1.71,
        stake=10.0,
    )
    with pytest.raises(ValueError):
        settle_bet_with_closing(
            record["bet_id"],
            "win",
            closing_odds=1.0,
            ledger_path=ledger_path,
        )


def test_summarize_betting_ledger_includes_clv_metrics():
    ledger_path = _workspace_ledger_path()

    first = append_bet(
        ledger_path=ledger_path,
        match_time="2026-03-16T13:00:00Z",
        league_code="FST",
        team1_name="Bilibili Gaming",
        team2_name="BNK FEARX",
        market="moneyline",
        selection="Bilibili Gaming",
        odds=1.91,
        fair_odds=1.71,
        stake=10.0,
    )
    settle_bet_with_closing(
        first["bet_id"],
        "win",
        closing_odds=1.80,
        ledger_path=ledger_path,
    )

    second = append_bet(
        ledger_path=ledger_path,
        match_time="2026-03-17T15:00:00Z",
        league_code="FST",
        team1_name="T1",
        team2_name="GenG",
        market="moneyline",
        selection="T1",
        odds=2.10,
        fair_odds=2.30,
        stake=10.0,
    )
    settle_bet_with_closing(
        second["bet_id"],
        "loss",
        closing_odds=2.25,
        ledger_path=ledger_path,
    )

    summary = summarize_betting_ledger(ledger_path)
    assert summary["clv_sample_size"] == 2
    assert summary["positive_clv_rate_pct"] == 50.0
    first_clv = (1.91 - 1.80) / 1.80 * 100.0
    second_clv = (2.10 - 2.25) / 2.25 * 100.0
    expected_mean = (first_clv + second_clv) / 2.0
    assert pytest.approx(summary["average_clv_edge_pct"], rel=1e-6) == expected_mean


def test_summarize_betting_ledger_reports_zero_clv_when_empty():
    ledger_path = _workspace_ledger_path()
    summary = summarize_betting_ledger(ledger_path)
    assert summary["clv_sample_size"] == 0
    assert summary["average_clv_edge_pct"] == 0.0
    assert summary["positive_clv_rate_pct"] == 0.0
