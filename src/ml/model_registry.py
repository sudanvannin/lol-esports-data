"""Runtime model registry for production scoring."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULT_MODEL_REGISTRY_PATH = Path("data/models/model_registry.json")
SUPPORTED_WINNER_MODEL_TYPES = {"baseline", "robust"}


def build_default_model_registry() -> dict[str, Any]:
    """Return the default runtime registry payload."""
    return {
        "version": 1,
        "winner_model": {
            "active_entry": "baseline_latest",
            "entries": {
                "baseline_latest": {
                    "model_type": "baseline",
                    "run_pointer": "data/models/prematch_baseline/latest_run.json",
                    "notes": "Default baseline latest pointer.",
                },
                "robust_latest": {
                    "model_type": "robust",
                    "run_pointer": "data/models/prematch_robust/latest_run.json",
                    "notes": "Default robust latest pointer.",
                },
            },
        },
    }


def _normalize_winner_entry(entry_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    model_type = str(payload.get("model_type", "")).strip().lower()
    if model_type not in SUPPORTED_WINNER_MODEL_TYPES:
        raise ValueError(
            f"Unsupported winner model_type for entry '{entry_name}': {model_type!r}"
        )

    run_pointer = payload.get("run_pointer")
    run_dir = payload.get("run_dir")
    if not run_pointer and not run_dir:
        raise ValueError(
            f"Winner model entry '{entry_name}' must define run_pointer or run_dir"
        )

    normalized = {
        "model_type": model_type,
        "notes": str(payload.get("notes", "")).strip(),
    }
    if run_pointer:
        normalized["run_pointer"] = str(run_pointer)
    if run_dir:
        normalized["run_dir"] = str(run_dir)
    return normalized


def normalize_model_registry(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one registry payload."""
    normalized = build_default_model_registry()
    if not payload:
        return normalized

    winner_payload = payload.get("winner_model", {})
    entries_payload = winner_payload.get("entries", {})
    normalized_entries: dict[str, dict[str, Any]] = {}

    for entry_name, entry_payload in entries_payload.items():
        normalized_entries[str(entry_name)] = _normalize_winner_entry(
            str(entry_name),
            entry_payload,
        )

    if normalized_entries:
        normalized["winner_model"]["entries"] = normalized_entries

    active_entry = str(
        winner_payload.get(
            "active_entry",
            normalized["winner_model"]["active_entry"],
        )
    ).strip()
    if active_entry not in normalized["winner_model"]["entries"]:
        raise ValueError(f"Active winner model entry not found: {active_entry}")
    normalized["winner_model"]["active_entry"] = active_entry

    version = payload.get("version")
    if version is not None:
        normalized["version"] = int(version)
    return normalized


def load_model_registry(
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
    *,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """Load the runtime registry, optionally creating the default file."""
    registry_path = Path(registry_path)
    if not registry_path.exists():
        payload = build_default_model_registry()
        if create_if_missing:
            save_model_registry(payload, registry_path=registry_path)
        return payload

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    return normalize_model_registry(payload)


def save_model_registry(
    payload: dict[str, Any],
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> Path:
    """Persist the normalized runtime registry."""
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_model_registry(payload)
    registry_path.write_text(
        json.dumps(normalized, indent=2),
        encoding="utf-8",
    )
    return registry_path


def list_winner_model_entries(
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> dict[str, dict[str, Any]]:
    """Return all configured winner model entries."""
    payload = load_model_registry(registry_path)
    entries = payload["winner_model"]["entries"]
    return deepcopy(entries)


def resolve_active_winner_model_entry(
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Return the active winner model config."""
    payload = load_model_registry(registry_path)
    winner_payload = payload["winner_model"]
    active_entry_name = winner_payload["active_entry"]
    entry = deepcopy(winner_payload["entries"][active_entry_name])
    entry["entry_name"] = active_entry_name
    return entry


def upsert_winner_model_entry(
    *,
    entry_name: str,
    model_type: str,
    run_pointer: str | Path | None = None,
    run_dir: str | Path | None = None,
    notes: str | None = None,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
    set_active: bool = False,
) -> dict[str, Any]:
    """Insert or replace one winner model entry."""
    payload = load_model_registry(registry_path)
    normalized_entry = _normalize_winner_entry(
        entry_name,
        {
            "model_type": model_type,
            "run_pointer": str(run_pointer) if run_pointer is not None else None,
            "run_dir": str(run_dir) if run_dir is not None else None,
            "notes": notes or "",
        },
    )
    payload["winner_model"]["entries"][entry_name] = normalized_entry
    if set_active:
        payload["winner_model"]["active_entry"] = entry_name
    save_model_registry(payload, registry_path=registry_path)
    resolved = deepcopy(normalized_entry)
    resolved["entry_name"] = entry_name
    resolved["active"] = payload["winner_model"]["active_entry"] == entry_name
    return resolved


def activate_winner_model_entry(
    entry_name: str,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Mark one winner model entry as active."""
    payload = load_model_registry(registry_path)
    if entry_name not in payload["winner_model"]["entries"]:
        raise ValueError(f"Unknown winner model entry: {entry_name}")
    payload["winner_model"]["active_entry"] = entry_name
    save_model_registry(payload, registry_path=registry_path)
    resolved = deepcopy(payload["winner_model"]["entries"][entry_name])
    resolved["entry_name"] = entry_name
    resolved["active"] = True
    return resolved
