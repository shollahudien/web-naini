from __future__ import annotations

import json
import math
import os
import threading
import uuid
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from .config import COL_BUTIR, COL_DATE, FORECAST_HISTORY_PATH

FORECAST_HISTORY_LOCK = threading.RLock()


def _date_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError):
        return str(value)[:10]


def _number(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clean_row(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    tanggal = _date_text(value.get("tanggal"))
    if not tanggal:
        return None
    actual = value.get("aktual_butir")
    actual_value = None if actual in (None, "") else round(_number(actual), 1)
    prediksi = round(_number(value.get("prediksi_dasar_butir")), 1)
    selisih = value.get("selisih_butir")
    if actual_value is not None:
        selisih_value = round(actual_value - prediksi, 1)
    elif selisih in (None, ""):
        selisih_value = None
    else:
        selisih_value = round(_number(selisih), 1)
    return {
        "tanggal": tanggal,
        "periode": str(value.get("periode") or "harian"),
        "label_periode": str(value.get("label_periode") or "Harian"),
        "level_layanan": round(_number(value.get("level_layanan"), 0.8), 2),
        "prediksi_dasar_butir": prediksi,
        "prediksi_total_butir": round(_number(value.get("prediksi_total_butir")), 1),
        "prediksi_porsi": round(_number(value.get("prediksi_porsi")), 1),
        "aktual_butir": actual_value,
        "selisih_butir": selisih_value,
        "status": (
            "Tercocok"
            if actual_value is not None
            else str(value.get("status") or "Menunggu data")
        ),
        "dibuat": str(value.get("dibuat") or ""),
        "diperbarui": str(value.get("diperbarui") or value.get("dibuat") or ""),
    }


def load_forecast_history(path: str | Path = FORECAST_HISTORY_PATH) -> list[dict]:
    target = Path(path)
    with FORECAST_HISTORY_LOCK:
        if not target.exists():
            return []
        try:
            with target.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(payload, list):
            return []
        rows = [row for item in payload if (row := _clean_row(item)) is not None]
    rows.sort(key=lambda row: row["tanggal"])
    return rows


def save_forecast_history(
    rows: list[dict], path: str | Path = FORECAST_HISTORY_PATH
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, ensure_ascii=False)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def upsert_forecast_history(
    records: list[dict], path: str | Path = FORECAST_HISTORY_PATH
) -> list[dict]:
    with FORECAST_HISTORY_LOCK:
        rows = load_forecast_history(path)
        by_date = {row["tanggal"]: row for row in rows}
        timestamp = pd.Timestamp.now().isoformat(timespec="seconds")
        for raw in records:
            row = _clean_row(raw)
            if row is None:
                continue
            previous = by_date.get(row["tanggal"], {})
            if previous.get("aktual_butir") is not None:
                row["aktual_butir"] = previous["aktual_butir"]
                row["selisih_butir"] = round(
                    float(previous["aktual_butir"]) - row["prediksi_dasar_butir"], 1
                )
                row["status"] = "Tercocok"
            elif previous.get("dibuat"):
                row["dibuat"] = previous["dibuat"]
            row["diperbarui"] = timestamp
            by_date[row["tanggal"]] = row
        result = sorted(by_date.values(), key=lambda row: row["tanggal"])
        save_forecast_history(result, path)
    return result


def match_forecast_history(
    panel: pd.DataFrame | None, path: str | Path = FORECAST_HISTORY_PATH
) -> list[dict]:
    if panel is None or getattr(panel, "empty", True):
        return load_forecast_history(path)
    actual_by_date: dict[str, float] = {}
    grouped = panel.groupby(COL_DATE, dropna=True)[COL_BUTIR].sum()
    for tanggal, butir in grouped.items():
        actual_by_date[_date_text(tanggal)] = round(_number(butir), 1)
    with FORECAST_HISTORY_LOCK:
        rows = load_forecast_history(path)
        changed = False
        for row in rows:
            actual = actual_by_date.get(row["tanggal"])
            if actual is None:
                continue
            if row.get("aktual_butir") != actual:
                row["aktual_butir"] = actual
                row["status"] = "Tercocok"
                changed = True
            row["selisih_butir"] = round(actual - row["prediksi_dasar_butir"], 1)
        if changed:
            save_forecast_history(rows, path)
    return rows


def record_forecast_range(
    payload: dict, panel: pd.DataFrame | None = None, path: str | Path = FORECAST_HISTORY_PATH
) -> list[dict]:
    timestamp = pd.Timestamp.now().isoformat(timespec="seconds")
    records: list[dict] = []
    for item in payload.get("harian", []) or []:
        tanggal = _date_text(item.get("tanggal"))
        if not tanggal:
            continue
        records.append(
            {
                "tanggal": tanggal,
                "periode": payload.get("periode", "harian"),
                "label_periode": payload.get("label_periode", "Harian"),
                "level_layanan": payload.get("level_layanan", 0.8),
                "prediksi_dasar_butir": item.get("dasar_butir", 0.0),
                "prediksi_total_butir": item.get("total_butir", 0.0),
                "prediksi_porsi": item.get("porsi", 0.0),
                "status": "Menunggu data",
                "dibuat": timestamp,
            }
        )
    rows = upsert_forecast_history(records, path)
    return match_forecast_history(panel, path)


def summarize_forecast_history(rows: list[dict]) -> dict:
    matched = [row for row in rows if row.get("aktual_butir") is not None]
    errors = [abs(float(row["selisih_butir"])) for row in matched if row.get("selisih_butir") is not None]
    return {
        "total": len(rows),
        "tercocok": len(matched),
        "menunggu": len(rows) - len(matched),
        "rata_selisih_butir": round(sum(errors) / len(errors), 1) if errors else 0.0,
    }
