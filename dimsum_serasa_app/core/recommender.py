"""Inferensi tiga model RF dan perhitungan rekomendasi produksi kuantil."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import (
    ACTIVE_COMBINATIONS,
    COL_BUTIR,
    COL_DATE,
    COL_UKURAN,
    COL_VARIAN,
    EVAL_METRICS_FILE,
    FEATURE_LABELS,
    FEATURE_VERSION,
    FORECAST_PERIODS,
    MODEL_FILES,
    MODELS_DIR,
    PCS_PER_PORSI,
    QUANTILES_FILE,
    SERVICE_LEVELS,
    UKURAN_TO_CODE,
    UNKNOWN_VALUE,
    VARIANTS,
    VARIAN_TO_CODE,
    service_key,
)
from .features import (
    append_prediction_rows,
    build_feature_frame,
    compute_size_proportions_28d,
    feature_columns,
)
from .preprocessing import ValidationError, summary_by_variant


class ModelNotAvailableError(RuntimeError):
    """Artefak model belum tersedia atau tidak kompatibel."""


def _as_date(value: object) -> date:
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise ModelNotAvailableError(f"File {path.name} tidak dapat dibaca.") from exc
    if not isinstance(payload, dict):
        raise ModelNotAvailableError(f"Isi {path.name} tidak sesuai format.")
    return payload


def load_artifacts() -> dict:
    """Muat model, kuantil, dan metrik; gagal dengan pesan yang informatif."""
    missing = [
        filename
        for filename in [*MODEL_FILES.values(), QUANTILES_FILE, EVAL_METRICS_FILE]
        if not (MODELS_DIR / filename).exists()
    ]
    if missing:
        raise ModelNotAvailableError(
            "Artefak model belum tersedia: "
            + ", ".join(missing)
            + ". Jalankan `python train_export_colab.py` terlebih dahulu."
        )

    models: dict = {}
    for level, filename in MODEL_FILES.items():
        try:
            bundle = joblib.load(MODELS_DIR / filename)
        except Exception as exc:
            raise ModelNotAvailableError(
                f"Model {filename} tidak dapat dimuat. Latih ulang model."
            ) from exc
        if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
            raise ModelNotAvailableError(f"Format {filename} tidak sesuai (model/features).")
        encodings = bundle.get("encodings", {})
        if (
            bundle.get("feature_version") != FEATURE_VERSION
            or list(bundle["features"]) != feature_columns(level)
            or encodings.get("varian") != VARIAN_TO_CODE
            or encodings.get("ukuran") != UKURAN_TO_CODE
        ):
            raise ModelNotAvailableError(
                f"Model {filename} tidak kompatibel dengan versi fitur saat ini. Latih ulang model."
            )
        models[level] = bundle

    return {
        "models": models,
        "quantiles": _read_json(MODELS_DIR / QUANTILES_FILE),
        "metrics": _read_json(MODELS_DIR / EVAL_METRICS_FILE),
    }


def _predict_frame(
    bundle: dict, augmented_panel: pd.DataFrame, level: str, target_date: date
) -> pd.DataFrame:
    frame = build_feature_frame(augmented_panel, level)
    future = frame[frame[COL_DATE] == target_date].copy()
    if future.empty:
        raise ModelNotAvailableError(f"Tidak ada baris prediksi untuk level {level}.")

    missing = [column for column in bundle["features"] if column not in future.columns]
    if missing:
        raise ModelNotAvailableError(
            f"Model {level} membutuhkan fitur yang hilang: {', '.join(missing)}. Latih ulang model."
        )
    values = np.asarray(bundle["model"].predict(future[bundle["features"]]), dtype=float)
    future["prediksi_butir"] = np.maximum(np.nan_to_num(values, nan=0.0), 0.0)
    return future


def _quantile_value(quantiles: dict, service_level: float) -> float:
    key = service_key(service_level)
    value = quantiles.get(key, quantiles.get(str(service_level), 0.0))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _recommendation(base_butir: float, buffer: float) -> int:
    return int(math.ceil(max(0.0, float(base_butir) + max(0.0, float(buffer)))))


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def feature_importance_insight(metrics: dict) -> list[dict]:
    insight = metrics.get("model_insight_adonan", {}) or {}
    raw = insight.get("top", []) or []
    result: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        feature = str(item.get("fitur") or item.get("feature") or "").strip()
        label = str(
            item.get("label")
            or FEATURE_LABELS.get(feature)
            or feature.replace("_", " ")
        ).strip()
        result.append(
            {
                "fitur": feature,
                "label": label,
                "penting": _safe_float(item.get("penting") or item.get("importance")),
            }
        )
    return result[:5]


def build_scenarios(comparison: list[dict], simulation: dict) -> list[dict]:
    by_label = {str(row.get("label")): row for row in comparison}
    by_key: dict[str, dict] = {}
    for key, value in simulation.items():
        if not isinstance(value, dict):
            continue
        by_key[str(key)] = value
        if "level" in value:
            by_key[str(value["level"])] = value

    def option(level: float) -> dict:
        label = f"{level * 100:.0f}%"
        row = by_label.get(label, {})
        historic = by_key.get(label) or by_key.get(service_key(level)) or {}
        return {
            "level": level,
            "label": label,
            "dasar": int(math.ceil(max(0.0, _safe_float(row.get("dasar"))))) if row else 0,
            "penyangga": int(math.ceil(max(0.0, _safe_float(row.get("penyangga"))))) if row else 0,
            "total": int(math.ceil(max(0.0, _safe_float(row.get("total"))))) if row else 0,
            "cukup": _safe_float(historic.get("proporsi_hari_tercukupi")),
            "sisa": _safe_float(historic.get("rata_rata_sisa_butir")),
            "historis_tersedia": bool(historic),
        }

    hemat = option(0.6)
    seimbang = option(0.8)
    cegah = [option(0.9), option(0.95)]
    cegah_utama = cegah[0]
    return [
        {
            "kunci": "hemat_sisa",
            "judul": "Hemat Sisa",
            "subjudul": "Level 60%",
            "gaya": "success",
            "disarankan": False,
            "utama": hemat,
            "opsi": [hemat],
        },
        {
            "kunci": "seimbang",
            "judul": "Seimbang / Disarankan",
            "subjudul": "Level 80%",
            "gaya": "primary",
            "disarankan": True,
            "utama": seimbang,
            "opsi": [seimbang],
        },
        {
            "kunci": "cegah_stok_habis",
            "judul": "Cegah Stok Habis",
            "subjudul": "Level 90%",
            "gaya": "warning",
            "disarankan": False,
            "utama": cegah_utama,
            "opsi": cegah,
        },
    ]


def build_kitchen_allocation(
    total_butir: int, varian_frame: pd.DataFrame, proportions: pd.DataFrame
) -> pd.DataFrame:
    total = int(max(0, math.ceil(_safe_float(total_butir))))
    shares = varian_frame[[COL_VARIAN, "prediksi_butir"]].copy()
    shares["prediksi_butir"] = (
        pd.to_numeric(shares["prediksi_butir"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    shares = shares.set_index(COL_VARIAN).reindex(VARIANTS).fillna(0.0).reset_index()
    predicted_total = float(shares["prediksi_butir"].sum())
    if predicted_total > 0:
        shares["varian_share"] = shares["prediksi_butir"] / predicted_total
    else:
        shares["varian_share"] = 1.0 / len(VARIANTS)

    merged = shares[[COL_VARIAN, "varian_share"]].merge(
        proportions[[COL_VARIAN, COL_UKURAN, "proporsi"]], on=COL_VARIAN, how="left"
    )
    merged["proporsi"] = merged["proporsi"].fillna(0.0).clip(lower=0.0)
    raw = (total * merged["varian_share"] * merged["proporsi"]).to_numpy(dtype=float)
    allocated = np.floor(raw).astype(int)
    remaining = total - int(allocated.sum())
    if remaining > 0:
        positions = np.argsort(-(raw - allocated), kind="stable")[:remaining]
        allocated[positions] += 1

    result = merged[[COL_VARIAN, COL_UKURAN]].copy()
    result["varian_share"] = merged["varian_share"].to_numpy()
    result["proporsi_ukuran"] = merged["proporsi"].to_numpy()
    result["alokasi_butir"] = allocated
    pcs = np.asarray(result[COL_UKURAN].map(PCS_PER_PORSI), dtype=float)
    result["alokasi_porsi"] = allocated / np.where(pcs > 0, pcs, 1.0)
    result = result.sort_values(
        [COL_VARIAN, COL_UKURAN],
        key=lambda column: column.map(VARIAN_TO_CODE if column.name == COL_VARIAN else UKURAN_TO_CODE),
    ).reset_index(drop=True)
    return result


def filter_active_combinations(allocation: pd.DataFrame) -> pd.DataFrame:
    keys = list(zip(allocation[COL_VARIAN], allocation[COL_UKURAN], strict=True))
    active = set(ACTIVE_COMBINATIONS)
    mask = [key in active for key in keys]
    if not any(mask):
        return allocation.copy().reset_index(drop=True)
    return allocation.loc[mask].copy().reset_index(drop=True)


def build_production_context(adonan_frame: pd.DataFrame, target_date: date) -> dict:
    rows = adonan_frame[adonan_frame[COL_DATE] == _as_date(target_date)]
    if rows.empty:
        return {
            "flags": {},
            "conditions": [],
            "level": 0.8,
            "level_label": "80%",
            "message": "Informasi kondisi hari target belum tersedia.",
            "tone": "netral",
            "perlu_perhatian": False,
        }
    flags_row = rows.iloc[0]

    def on(name: str) -> bool:
        return _safe_float(flags_row.get(name), 0.0) == 1.0

    flags = {
        "habis_kemarin": on("habis_kemarin"),
        "is_weekend": on("is_weekend"),
        "is_holiday": on("is_holiday"),
        "is_pre_holiday": on("is_pre_holiday"),
        "is_after_closed": on("is_after_closed"),
    }
    conditions: list[str] = []
    level = 0.8
    if flags["habis_kemarin"]:
        conditions.append("kemarin stok dapur habis")
        level = max(level, 0.9)
    if flags["is_weekend"]:
        conditions.append("hari yang diprediksi jatuh pada akhir pekan")
        level = max(level, 0.9)
    if flags["is_holiday"]:
        conditions.append("hari yang diprediksi adalah hari libur")
        level = max(level, 0.9)
    if flags["is_pre_holiday"]:
        conditions.append("besok hari libur")
        level = max(level, 0.9)
    if flags["is_after_closed"]:
        conditions.append("sebelum hari ini ada hari tutup")
        level = max(level, 0.9)

    if not conditions:
        return {
            "flags": flags,
            "conditions": [],
            "level": level,
            "level_label": f"{level * 100:.0f}%",
            "message": (
                "Kondisi hari target terbilang normal. Level 80% tetap disarankan sebagai "
                "titik tengah antara kecukupan produksi dan sisa adonan."
            ),
            "tone": "normal",
            "perlu_perhatian": False,
        }

    if flags["habis_kemarin"] and flags["is_weekend"]:
        message = (
            "Kemarin stok dapur habis dan hari yang diprediksi jatuh pada akhir pekan — "
            "pertimbangkan memilih level layanan 90% untuk mengurangi risiko kehabisan stok."
        )
    else:
        joined = (
            ", ".join(conditions[:-1]) + " dan " + conditions[-1]
            if len(conditions) > 1
            else conditions[0]
        )
        message = (
            f"Terdapat kondisi khusus ({joined}) — pertimbangkan memilih level layanan "
            f"{level * 100:.0f}% untuk mengurangi risiko kehabisan stok."
        )
    return {
        "flags": flags,
        "conditions": conditions,
        "level": level,
        "level_label": f"{level * 100:.0f}%",
        "message": message,
        "tone": "waspada",
        "perlu_perhatian": True,
    }


def build_smart_alerts(
    adonan_frame: pd.DataFrame, target_date: date, context: dict | None = None
) -> list[dict]:
    active_context = context or build_production_context(adonan_frame, target_date)
    if not active_context.get("perlu_perhatian"):
        return []
    return [
        {
            "judul": "Smart Production Alert",
            "pesan": active_context["message"],
            "level": active_context["level_label"],
            "level_value": active_context["level"],
            "kondisi": active_context["conditions"],
        }
    ]


def variant_strategies(panel: pd.DataFrame) -> dict[str, dict]:
    summary = summary_by_variant(panel)
    frame = build_feature_frame(panel, "varian")
    latest_date = frame[COL_DATE].max()
    latest = (
        frame[frame[COL_DATE] == latest_date]
        .groupby(COL_VARIAN, as_index=False)
        .agg(
            hit_rate_14=("hit_rate_14", "last"),
            zero_streak=("zero_streak", "last"),
        )
    )
    joined = summary[[COL_VARIAN, "total_butir", "persentase"]].merge(
        latest, on=COL_VARIAN, how="left"
    )
    result: dict[str, dict] = {}
    for row in joined.itertuples(index=False):
        share = max(0.0, _safe_float(row.persentase))
        hit = _safe_float(row.hit_rate_14)
        streak = _safe_float(row.zero_streak, float(UNKNOWN_VALUE))
        if streak >= 5 or hit < 0.4 or share < 8:
            label = "Produksi Terbatas / Sesuai Pesanan"
            tone = "warning"
            if streak >= 5:
                reason = f"Rentetan {streak:.0f} hari tanpa penjualan terakhir."
            elif hit < 0.4:
                reason = f"Hanya {hit * 100:.0f}% hari terjual dalam 14 hari terakhir."
            else:
                reason = f"Kontribusi {share:.1f}% dari total butir."
        elif share >= 20 and hit >= 0.7 and streak <= 2:
            label = "Prioritas Produksi"
            tone = "success"
            reason = (
                f"Kontribusi {share:.1f}% dan {hit * 100:.0f}% hari terjual "
                "dalam 14 hari terakhir."
            )
        else:
            label = "Produksi Terukur"
            tone = "primary"
            reason = (
                f"Kontribusi {share:.1f}% dengan {hit * 100:.0f}% hari terjual "
                "dalam 14 hari terakhir."
            )
        result[str(row.Varian)] = {
            "label": label,
            "tone": tone,
            "alasan": reason,
            "persentase": round(share, 1),
            "hit_rate_14": round(hit, 3),
            "zero_streak": round(streak, 1),
        }
    return result


def _validated_prediction_input(
    panel: pd.DataFrame, target_date: date, service_level: float
) -> tuple[date, float]:
    if panel is None or panel.empty:
        raise ValidationError("Dataset aktif belum tersedia. Unggah data terlebih dahulu.")
    normalized_date = _as_date(target_date)
    last_date = max(_as_date(value) for value in panel[COL_DATE])
    if normalized_date <= last_date:
        raise ValidationError(
            "Tanggal prediksi harus setelah tanggal operasional terakhir di dataset."
        )
    level = float(service_level)
    if level not in SERVICE_LEVELS:
        raise ValidationError("Level layanan tidak dikenali.")
    return normalized_date, level


def _predict_one(
    artifacts: dict, panel: pd.DataFrame, target_date: date, service_level: float
) -> dict:
    augmented = append_prediction_rows(panel, target_date)

    menu_frame = _predict_frame(artifacts["models"]["menu_ukuran"], augmented, "menu_ukuran", target_date)
    varian_frame = _predict_frame(artifacts["models"]["varian"], augmented, "varian", target_date)
    adonan_frame = _predict_frame(artifacts["models"]["adonan"], augmented, "adonan", target_date)

    menu = menu_frame[[COL_VARIAN, COL_UKURAN, "pcs_per_porsi", "prediksi_butir"]].copy()
    menu["prediksi_porsi"] = menu["prediksi_butir"] / menu["pcs_per_porsi"]
    menu = menu.sort_values(
        [COL_VARIAN, COL_UKURAN],
        key=lambda column: column.map(VARIAN_TO_CODE if column.name == COL_VARIAN else UKURAN_TO_CODE),
    ).reset_index(drop=True)

    varian = varian_frame[[COL_VARIAN, "prediksi_butir"]].copy()
    proportions = compute_size_proportions_28d(panel)

    allocation = varian.merge(proportions, on=COL_VARIAN, how="left")
    allocation["alokasi_butir"] = allocation["prediksi_butir"] * allocation["proporsi"]
    allocation["alokasi_porsi"] = allocation["alokasi_butir"] / allocation[COL_UKURAN].map(
        PCS_PER_PORSI
    )
    allocation = allocation[[COL_VARIAN, COL_UKURAN, "proporsi", "alokasi_butir", "alokasi_porsi"]]

    weighted = allocation.assign(
        _pcs=allocation[COL_UKURAN].map(PCS_PER_PORSI).astype(float)
    )
    weighted["_bobot"] = weighted["_pcs"] * weighted["proporsi"]
    pcs_by_variant = (
        weighted.groupby(COL_VARIAN, as_index=False)
        .agg(_bobot=("_bobot", "sum"), _total=("proporsi", "sum"))
    )
    pcs_by_variant["pcs_rata_rata"] = np.where(
        pcs_by_variant["_total"] > 0,
        pcs_by_variant["_bobot"] / pcs_by_variant["_total"].replace(0, np.nan),
        float(np.mean(list(PCS_PER_PORSI.values()))),
    )
    pcs_by_variant = pcs_by_variant[[COL_VARIAN, "pcs_rata_rata"]]
    varian = varian.merge(pcs_by_variant, on=COL_VARIAN, how="left")
    varian["prediksi_porsi"] = varian["prediksi_butir"] / varian["pcs_rata_rata"]
    varian = varian[[COL_VARIAN, "prediksi_butir", "prediksi_porsi"]]
    varian = varian.sort_values(
        COL_VARIAN, key=lambda column: column.map(VARIAN_TO_CODE)
    ).reset_index(drop=True)

    base_butir = float(adonan_frame["prediksi_butir"].iloc[0])
    buffer = max(0.0, _quantile_value(artifacts["quantiles"], service_level))
    total_rekomendasi = _recommendation(base_butir, buffer)
    alokasi_dapur = build_kitchen_allocation(total_rekomendasi, varian, proportions)
    alokasi_aktif = filter_active_combinations(alokasi_dapur)
    smart_context = build_production_context(adonan_frame, target_date)
    smart_alerts = build_smart_alerts(adonan_frame, target_date, smart_context)
    comparison = []
    for level in SERVICE_LEVELS:
        level_buffer = max(0.0, _quantile_value(artifacts["quantiles"], level))
        comparison.append(
            {
                "level": level,
                "label": f"{level * 100:.0f}%",
                "kuantil": level_buffer,
                "penyangga": math.ceil(level_buffer),
                "dasar": math.ceil(max(0.0, base_butir)),
                "total": _recommendation(base_butir, level_buffer),
                "aktif": abs(level - float(service_level)) < 1e-9,
            }
        )

    return {
        "tanggal": target_date,
        "level_layanan": float(service_level),
        "kuantil": buffer,
        "dasar_butir": base_butir,
        "total_butir": total_rekomendasi,
        "rekomendasi_butir": total_rekomendasi,
        "menu": menu,
        "varian": varian,
        "alokasi": allocation,
        "alokasi_dapur": alokasi_dapur,
        "alokasi_aktif": alokasi_aktif,
        "proporsi": proportions,
        "perbandingan": comparison,
        "smart_alerts": smart_alerts,
        "smart_context": smart_context,
    }


def predict_next(
    panel: pd.DataFrame, target_date: date, service_level: float
) -> dict:
    """Prediksi 1 hari ke depan beserta rekomendasi adonan dasar."""
    target_date, service_level = _validated_prediction_input(
        panel, target_date, service_level
    )
    return _predict_one(load_artifacts(), panel, target_date, service_level)


def _append_predicted_day(panel: pd.DataFrame, prediction: dict) -> pd.DataFrame:
    """Tambahkan hasil prediksi sebagai riwayat untuk hari berikutnya."""
    augmented = append_prediction_rows(panel, prediction["tanggal"])
    lookup = {
        (str(row.Varian), str(row.Ukuran)): float(row.prediksi_butir)
        for row in prediction["menu"].itertuples(index=False)
    }
    keys = list(zip(augmented[COL_VARIAN], augmented[COL_UKURAN], strict=True))
    candidates = np.asarray([lookup.get(key, 0.0) for key in keys], dtype=float)
    is_target = augmented[COL_DATE].map(_as_date) == prediction["tanggal"]
    augmented.loc[is_target, COL_BUTIR] = candidates[is_target.to_numpy()]
    return augmented


def predict_range(
    panel: pd.DataFrame,
    target_date: date,
    service_level: float,
    periode: str = "harian",
) -> dict:
    """Prediksi khusus 1 hari operasional ke depan (t+1)."""
    periode = "harian"
    if periode not in FORECAST_PERIODS:
        raise ValidationError("Periode prediksi tidak dikenali.")
    target_date, service_level = _validated_prediction_input(
        panel, target_date, service_level
    )
    artifacts = load_artifacts()
    jumlah_hari = int(FORECAST_PERIODS[periode]["hari"])

    working = panel.copy()
    current_date = target_date
    hari: list[dict] = []
    for _ in range(jumlah_hari):
        prediction = _predict_one(artifacts, working, current_date, service_level)
        hari.append(prediction)
        working = _append_predicted_day(working, prediction)
        current_date += timedelta(days=1)

    menu_parts = []
    for prediction in hari:
        part = prediction["menu"].copy()
        part["_tanggal"] = prediction["tanggal"]
        menu_parts.append(part)
    menu_all = pd.concat(menu_parts, ignore_index=True)

    per_menu = (
        menu_all.groupby([COL_VARIAN, COL_UKURAN], as_index=False)
        .agg(
            pcs_per_porsi=("pcs_per_porsi", "first"),
            prediksi_butir=("prediksi_butir", "sum"),
        )
    )
    per_menu["prediksi_porsi"] = per_menu["prediksi_butir"] / per_menu["pcs_per_porsi"]
    per_menu = per_menu.sort_values(
        [COL_VARIAN, COL_UKURAN],
        key=lambda column: column.map(VARIAN_TO_CODE if column.name == COL_VARIAN else UKURAN_TO_CODE),
    ).reset_index(drop=True)

    per_varian = (
        per_menu.groupby(COL_VARIAN, as_index=False)
        .agg(prediksi_butir=("prediksi_butir", "sum"), prediksi_porsi=("prediksi_porsi", "sum"))
    )
    per_varian = per_varian.sort_values(
        COL_VARIAN, key=lambda column: column.map(VARIAN_TO_CODE)
    ).reset_index(drop=True)

    harian = [
        {
            "tanggal": prediction["tanggal"],
            "dasar_butir": prediction["dasar_butir"],
            "kuantil": prediction["kuantil"],
            "total_butir": prediction["total_butir"],
            "menu_butir": float(prediction["menu"]["prediksi_butir"].sum()),
            "porsi": float(prediction["menu"]["prediksi_porsi"].sum()),
        }
        for prediction in hari
    ]
    total_dasar = float(sum(prediction["dasar_butir"] for prediction in hari))
    total_butir = int(sum(prediction["total_butir"] for prediction in hari))
    alokasi_dapur = build_kitchen_allocation(
        total_butir, per_varian, hari[0]["proporsi"]
    )
    alokasi_aktif = filter_active_combinations(alokasi_dapur)
    ringkasan = {
        "total_dasar_butir": total_dasar,
        "total_butir": total_butir,
        "total_porsi": float(per_menu["prediksi_porsi"].sum()),
        "rata_dasar_butir": total_dasar / jumlah_hari,
        "rata_total_butir": total_butir / jumlah_hari,
        "alokasi_dapur": alokasi_dapur,
        "alokasi_aktif": alokasi_aktif,
    }

    return {
        "periode": periode,
        "label_periode": FORECAST_PERIODS[periode]["label"],
        "tanggal_mulai": hari[0]["tanggal"],
        "tanggal_akhir": hari[-1]["tanggal"],
        "jumlah_hari": jumlah_hari,
        "results": hari[0],
        "hari": hari,
        "harian": harian,
        "ringkasan": ringkasan,
        "per_menu": per_menu,
        "per_varian": per_varian,
    }
