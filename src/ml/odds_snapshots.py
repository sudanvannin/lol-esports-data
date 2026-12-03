"""Persistent odds snapshot tracking for pre-bet edge workflows."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.bookmaker_value import (
    DEFAULT_BOOKMAKER,
    _resolve_market_context,
    normalize_moneyline_market_frame,
    score_moneyline_frame,
)
from src.ml.model_registry import DEFAULT_MODEL_REGISTRY_PATH
from src.ml.winner_scorer import build_winner_scorer

DEFAULT_ODDS_SNAPSHOTS_RAW_PATH = Path("data/tracking/odds_snapshots_raw.parquet")
DEFAULT_ODDS_SNAPSHOTS_NORMALIZED_PATH = Path("data/tracking/odds_snapshots_norm.parquet")
DEFAULT_ODDS_SNAPSHOTS_SCORED_PATH = Path("data/tracking/odds_snapshots_scored.parquet")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is None:
            value = value.tz_localize("UTC")
        else:
            value = value.tz_convert("UTC")
        return value.isoformat()
    return value


def _normalize_timestamp(value: Any, *, fallback: str | None = None) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        if fallback is not None:
            return fallback
        return _utc_now_iso()
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.isoformat()


def _row_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        _sanitize_json_value(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def load_snapshot_table(path: Path) -> pd.DataFrame:
    """Load one snapshot parquet table if it exists."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def save_snapshot_table(frame: pd.DataFrame, path: Path) -> Path:
    """Persist one snapshot table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def append_snapshot_rows(
    frame: pd.DataFrame,
    path: Path,
    *,
    unique_key: str,
) -> dict[str, Any]:
    """Append rows to one parquet table, de-duplicating by key."""
    if frame.empty:
        rows_before = int(len(load_snapshot_table(path)))
        return {
            "path": str(path),
            "rows_before": rows_before,
            "rows_after": rows_before,
            "rows_added": 0,
        }

    existing = load_snapshot_table(path)
    if existing.empty:
        combined = frame.copy()
        rows_before = 0
    else:
        rows_before = int(len(existing))
        all_columns = sorted(set(existing.columns).union(frame.columns))
        combined = pd.concat(
            [
                existing.reindex(columns=all_columns),
                frame.reindex(columns=all_columns),
            ],
            ignore_index=True,
        )
    if unique_key in combined.columns:
        combined = combined.drop_duplicates(subset=[unique_key], keep="last").reset_index(
            drop=True
        )
    save_snapshot_table(combined, path)
    return {
        "path": str(path),
        "rows_before": rows_before,
        "rows_after": int(len(combined)),
        "rows_added": int(len(combined) - rows_before),
    }


def _build_raw_snapshot_records(
    source_df: pd.DataFrame,
    normalized_df: pd.DataFrame,
    *,
    captured_at: str,
    imported_at: str,
    source_name: str,
    input_path: str,
    default_bookmaker: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    normalized_rows = normalized_df.to_dict(orient="records")
    source_rows = source_df.to_dict(orient="records")
    for raw_row, normalized_row in zip(source_rows, normalized_rows, strict=False):
        bookmaker = normalized_row.get("bookmaker") or default_bookmaker
        fingerprint_payload = {
            "captured_at": captured_at,
            "bookmaker": bookmaker,
            "match_time": normalized_row.get("match_time"),
            "team1": normalized_row.get("team1"),
            "team2": normalized_row.get("team2"),
            "team1_odds": normalized_row.get("team1_odds"),
            "team2_odds": normalized_row.get("team2_odds"),
        }
        records.append(
            {
                "snapshot_row_id": _row_fingerprint(fingerprint_payload),
                "captured_at": captured_at,
                "imported_at": imported_at,
                "source_name": source_name,
                "input_path": input_path,
                "bookmaker": str(bookmaker),
                "match_time": str(normalized_row.get("match_time") or ""),
                "team1": str(normalized_row.get("team1") or ""),
                "team2": str(normalized_row.get("team2") or ""),
                "team1_odds": pd.to_numeric(
                    normalized_row.get("team1_odds"), errors="coerce"
                ),
                "team2_odds": pd.to_numeric(
                    normalized_row.get("team2_odds"), errors="coerce"
                ),
                "raw_payload_json": json.dumps(
                    _sanitize_json_value(raw_row),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
    return records


def _build_normalized_snapshot_records(
    normalized_df: pd.DataFrame,
    *,
    captured_at: str,
    imported_at: str,
    source_name: str,
    input_path: str,
    default_bookmaker: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in normalized_df.to_dict(orient="records"):
        bookmaker = row.get("bookmaker") or default_bookmaker
        fingerprint_payload = {
            "captured_at": captured_at,
            "bookmaker": bookmaker,
            "match_time": row.get("match_time"),
            "team1": row.get("team1"),
            "team2": row.get("team2"),
            "team1_odds": row.get("team1_odds"),
            "team2_odds": row.get("team2_odds"),
        }
        context = _resolve_market_context(row)
        normalized_record = dict(row)
        normalized_record.update(
            {
                "snapshot_row_id": _row_fingerprint(fingerprint_payload),
                "captured_at": captured_at,
                "imported_at": imported_at,
                "source_name": source_name,
                "input_path": input_path,
                "bookmaker": str(bookmaker),
                "league_code": context["league_code"],
                "split_name": context["split_name"],
                "patch_version": context["patch_version"],
                "best_of": int(context["best_of"]),
                "playoffs": bool(context["playoffs"]),
                "match_time_iso": context["match_time_iso"],
            }
        )
        records.append(normalized_record)
    return records


def import_odds_snapshot_csv(
    csv_path: Path,
    *,
    captured_at: str | None = None,
    source_name: str = "manual_csv_import",
    default_bookmaker: str = DEFAULT_BOOKMAKER,
    model_type: str | None = None,
    run_pointer: Path | str | None = None,
    run_dir: Path | str | None = None,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
    min_edge: float = 0.0,
    min_ev: float = 0.0,
    min_kelly: float = 0.0,
    raw_path: Path = DEFAULT_ODDS_SNAPSHOTS_RAW_PATH,
    normalized_path: Path = DEFAULT_ODDS_SNAPSHOTS_NORMALIZED_PATH,
    scored_path: Path = DEFAULT_ODDS_SNAPSHOTS_SCORED_PATH,
) -> dict[str, Any]:
    """Import one CSV of odds snapshots and persist raw, normalized and scored tables."""
    source_df = pd.read_csv(csv_path)
    normalized_df = normalize_moneyline_market_frame(source_df)
    imported_at = _utc_now_iso()

    if "captured_at" in normalized_df.columns:
        normalized_df["captured_at"] = normalized_df["captured_at"].apply(
            lambda value: _normalize_timestamp(value, fallback=imported_at)
        )
    else:
        normalized_df["captured_at"] = _normalize_timestamp(captured_at, fallback=imported_at)

    scorer = build_winner_scorer(
        model_type=model_type,
        run_pointer=run_pointer,
        run_dir=run_dir,
        registry_path=registry_path,
    )

    raw_records: list[dict[str, Any]] = []
    normalized_records: list[dict[str, Any]] = []
    scored_frames: list[pd.DataFrame] = []

    for captured_value, captured_frame in normalized_df.groupby("captured_at", sort=False):
        captured_value = _normalize_timestamp(captured_value, fallback=imported_at)
        raw_records.extend(
            _build_raw_snapshot_records(
                source_df.loc[captured_frame.index],
                captured_frame,
                captured_at=captured_value,
                imported_at=imported_at,
                source_name=source_name,
                input_path=str(csv_path),
                default_bookmaker=default_bookmaker,
            )
        )
        normalized_records.extend(
            _build_normalized_snapshot_records(
                captured_frame,
                captured_at=captured_value,
                imported_at=imported_at,
                source_name=source_name,
                input_path=str(csv_path),
                default_bookmaker=default_bookmaker,
            )
        )

        scored_frame = score_moneyline_frame(
            captured_frame,
            scorer=scorer,
            min_edge=min_edge,
            min_ev=min_ev,
            min_kelly=min_kelly,
            default_bookmaker=default_bookmaker,
        ).copy()
        scored_frame["captured_at"] = captured_value
        scored_frame["imported_at"] = imported_at
        scored_frame["source_name"] = source_name
        scored_frame["input_path"] = str(csv_path)
        scored_frame["snapshot_row_id"] = scored_frame.apply(
            lambda row, captured_at=captured_value: _row_fingerprint(
                {
                    "captured_at": captured_at,
                    "bookmaker": row.get("bookmaker"),
                    "match_time": row.get("match_time"),
                    "team1": row.get("input_team1") or row.get("team1_name") or row.get("team1"),
                    "team2": row.get("input_team2") or row.get("team2_name") or row.get("team2"),
                    "team1_odds": row.get("team1_odds"),
                    "team2_odds": row.get("team2_odds"),
                }
            ),
            axis=1,
        )
        scored_frames.append(scored_frame)

    raw_df = pd.DataFrame(raw_records)
    normalized_records_df = pd.DataFrame(normalized_records)
    scored_df = (
        pd.concat(scored_frames, ignore_index=True) if scored_frames else pd.DataFrame()
    )

    raw_result = append_snapshot_rows(raw_df, raw_path, unique_key="snapshot_row_id")
    normalized_result = append_snapshot_rows(
        normalized_records_df,
        normalized_path,
        unique_key="snapshot_row_id",
    )
    scored_result = append_snapshot_rows(
        scored_df,
        scored_path,
        unique_key="snapshot_row_id",
    )

    edge_board_df = build_edge_board(scored_df, recommended_only=False)
    meta = build_edge_board_meta(load_snapshot_table(scored_path))

    return {
        "input_path": str(csv_path),
        "source_name": source_name,
        "captured_at_values": sorted(normalized_df["captured_at"].dropna().astype(str).unique().tolist()),
        "rows_imported": int(len(source_df)),
        "rows_normalized": int(len(normalized_records_df)),
        "rows_scored": int(scored_df["score_available"].fillna(False).sum())
        if not scored_df.empty and "score_available" in scored_df.columns
        else 0,
        "recommendations": int(scored_df["recommend_bet"].fillna(False).sum())
        if not scored_df.empty and "recommend_bet" in scored_df.columns
        else 0,
        "raw_table": raw_result,
        "normalized_table": normalized_result,
        "scored_table": scored_result,
        "latest_edge_board_rows": int(len(edge_board_df)),
        "edge_board_meta": meta,
    }


def build_edge_board(
    scored_df: pd.DataFrame,
    *,
    league: str | None = None,
    bookmaker: str | None = None,
    recommended_only: bool = True,
    limit: int = 100,
) -> pd.DataFrame:
    """Build the latest edge board view from scored snapshots."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    board = scored_df.copy()
    if "captured_at" in board.columns:
        board["captured_at"] = pd.to_datetime(
            board["captured_at"], utc=True, errors="coerce"
        )
    else:
        board["captured_at"] = pd.NaT

    if "league_code" in board.columns and league:
        board = board.loc[board["league_code"] == league].copy()
    if "bookmaker" in board.columns and bookmaker:
        board = board.loc[board["bookmaker"] == bookmaker].copy()
    if recommended_only and "recommend_bet" in board.columns:
        board = board.loc[board["recommend_bet"].fillna(False)].copy()
    if board.empty:
        return board

    if "team1_name" not in board.columns:
        board["team1_name"] = board.get("input_team1", "")
    if "team2_name" not in board.columns:
        board["team2_name"] = board.get("input_team2", "")

    board["match_key"] = board.apply(
        lambda row: str(row.get("match_id") or "").strip()
        or "||".join(
            [
                str(row.get("league_code") or row.get("league") or "").strip(),
                str(row.get("match_time") or "").strip(),
                str(row.get("team1_name") or row.get("input_team1") or "").strip(),
                str(row.get("team2_name") or row.get("input_team2") or "").strip(),
            ]
        ),
        axis=1,
    )
    board["recommended_ev_pct"] = pd.to_numeric(
        board.get("recommended_ev_pct"),
        errors="coerce",
    )
    board["recommended_edge_pct"] = pd.to_numeric(
        board.get("recommended_edge_pct"),
        errors="coerce",
    )
    board["recommended_kelly_pct"] = pd.to_numeric(
        board.get("recommended_kelly_pct"),
        errors="coerce",
    )
    board = board.sort_values(
        [
            "captured_at",
            "recommend_bet",
            "recommended_ev_pct",
            "recommended_edge_pct",
            "match_time",
        ],
        ascending=[False, False, False, False, True],
        kind="stable",
    )
    board = board.drop_duplicates(
        subset=["match_key", "bookmaker"],
        keep="first",
    ).reset_index(drop=True)
    return board.head(limit).drop(columns=["match_key"], errors="ignore")


def build_edge_board_meta(scored_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize one scored snapshot table for UI and uploads."""
    if scored_df is None or scored_df.empty:
        return {
            "source": "local_tracking_empty",
            "row_count": 0,
            "recommendation_count": 0,
            "latest_captured_at": None,
            "bookmaker_count": 0,
            "model_run_ids": [],
        }

    captured_at = pd.to_datetime(
        scored_df.get("captured_at", pd.Series(dtype=object)),
        utc=True,
        errors="coerce",
    )
    model_run_ids = sorted(
        {
            str(value)
            for value in scored_df.get("model_run_id", pd.Series(dtype=object)).dropna().tolist()
            if str(value).strip()
        }
    )
    return {
        "source": "local_tracking",
        "row_count": int(len(scored_df)),
        "recommendation_count": int(scored_df["recommend_bet"].fillna(False).sum())
        if "recommend_bet" in scored_df.columns
        else 0,
        "latest_captured_at": (
            captured_at.max().isoformat() if captured_at.notna().any() else None
        ),
        "bookmaker_count": int(
            scored_df.get("bookmaker", pd.Series(dtype=object)).dropna().astype(str).nunique()
        )
        if "bookmaker" in scored_df.columns
        else 0,
        "model_run_ids": model_run_ids,
    }
