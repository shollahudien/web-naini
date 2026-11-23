"""Rekayasa fitur tiga tingkat dengan pergeseran anti-leakage."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import (
    COL_BUTIR,
    COL_DATE,
    COL_STOK_HABIS,
    COL_UKURAN,
    COL_VARIAN,
    GORENG_RELEASE_DATE,
    GORENG_VARIANT,
    HOLIDAY_DATES,
    MAX_ZERO_STREAK,
    PCS_PER_PORSI,
    PROPORTION_WINDOW,
    SIZES,
    UKURAN_TO_CODE,
    UNKNOWN_VALUE,
    VARIANTS,
    VARIAN_TO_CODE,
)

CALENDAR_FEATURES = [
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "gap_hari_tutup",
    "is_after_closed",
    "is_holiday",
    "is_pre_holiday",
    "is_post_holiday",
]

LAG_FEATURES = ["lag_1", "lag_2", "lag_3", "lag_7", "lag_14"]

ROLL_FEATURES = [
    "roll_mean_3",
    "roll_mean_7",
    "roll_mean_14",
    "roll_mean_28",
    "roll_std_7",
    "roll_max_7",
]

INTERMITTENT_FEATURES = [
    "prev_is_zero",
    "zero_count_7",
    "hit_rate_7",
    "hit_rate_14",
    "nonzero_mean_14",
    "zero_streak",
]

IDENTITY_FEATURES = {
    "menu_ukuran": ["varian_code", "ukuran_code", "pcs_per_porsi"],
    "varian": ["varian_code"],
    "adonan": [],
}

HISTORY_FEATURES_BY_LEVEL = {
    "menu_ukuran": (
        ["habis_kemarin"]
        + LAG_FEATURES
        + ROLL_FEATURES
        + ["dow_mean_4"]
        + INTERMITTENT_FEATURES
    ),
    "varian": (
        ["habis_kemarin"]
        + LAG_FEATURES
        + ROLL_FEATURES
        + ["dow_mean_4"]
        + INTERMITTENT_FEATURES
    ),
    "adonan": ["habis_kemarin"] + LAG_FEATURES + ROLL_FEATURES + ["dow_mean_4"],
}

LEVEL_KEYS = {
    "menu_ukuran": [COL_VARIAN, COL_UKURAN],
    "varian": [COL_VARIAN],
    "adonan": [],
}


def feature_columns(level: str) -> list[str]:
    if level not in IDENTITY_FEATURES:
        raise ValueError(f"Level tidak dikenali: {level}")
    return IDENTITY_FEATURES[level] + CALENDAR_FEATURES + HISTORY_FEATURES_BY_LEVEL[level]


def _as_date(value: object) -> date:
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _sort_panel(panel: pd.DataFrame) -> pd.DataFrame:
    result = panel.copy()
    result["_variants_order"] = result[COL_VARIAN].map(VARIAN_TO_CODE)
    result["_sizes_order"] = result[COL_UKURAN].map(UKURAN_TO_CODE)
    result = result.sort_values([COL_DATE, "_variants_order", "_sizes_order"])
    return result.drop(columns=["_variants_order", "_sizes_order"]).reset_index(drop=True)


def _level_frame(panel: pd.DataFrame, level: str) -> tuple[pd.DataFrame, list[str]]:
    keys = LEVEL_KEYS[level]
    if level == "menu_ukuran":
        frame = panel[[COL_DATE, COL_VARIAN, COL_UKURAN, COL_BUTIR]].copy()
    elif level == "varian":
        frame = (
            panel.groupby([COL_DATE, COL_VARIAN], as_index=False, sort=False)[COL_BUTIR]
            .sum(min_count=1)
            .reset_index(drop=True)
        )
    elif level == "adonan":
        frame = (
            panel.groupby([COL_DATE], as_index=False, sort=False)[COL_BUTIR]
            .sum(min_count=1)
            .reset_index(drop=True)
        )
    else:
        raise ValueError(f"Level tidak dikenali: {level}")
    return frame, keys


def _history_piece(group: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    piece = group.sort_values(COL_DATE).reset_index(drop=True)
    series = piece[COL_BUTIR].astype(float)
    history = series.shift(1)

    result = pd.DataFrame({COL_DATE: piece[COL_DATE].to_numpy()})
    for key in keys:
        result[key] = piece[key].to_numpy()
    result["y"] = series.to_numpy()

    for lag in (1, 2, 3, 7, 14):
        result[f"lag_{lag}"] = series.shift(lag).to_numpy()

    result["roll_mean_3"] = history.rolling(3, min_periods=1).mean().to_numpy()
    result["roll_mean_7"] = history.rolling(7, min_periods=1).mean().to_numpy()
    result["roll_mean_14"] = history.rolling(14, min_periods=1).mean().to_numpy()
    result["roll_mean_28"] = history.rolling(28, min_periods=1).mean().to_numpy()
    result["roll_std_7"] = history.rolling(7, min_periods=2).std().to_numpy()
    result["roll_max_7"] = history.rolling(7, min_periods=1).max().to_numpy()

    dows = np.array([_as_date(value).weekday() for value in piece[COL_DATE]], dtype=int)
    values = series.to_numpy()
    dow_means: list[float] = []
    for position, dow in enumerate(dows):
        previous = np.flatnonzero(dows[:position] == dow)[-4:]
        if previous.size == 0:
            dow_means.append(np.nan)
        else:
            mean_value = np.nanmean(values[previous])
            dow_means.append(float(mean_value) if np.isfinite(mean_value) else np.nan)
    result["dow_mean_4"] = dow_means

    history_values = history.to_numpy()
    result["prev_is_zero"] = np.where(
        np.isnan(history_values), UNKNOWN_VALUE, (history_values == 0).astype(float)
    )
    zero_flag = pd.Series(np.where(np.isnan(history_values), np.nan, history_values == 0))
    hit_flag = pd.Series(np.where(np.isnan(history_values), np.nan, history_values > 0))
    result["zero_count_7"] = (
        zero_flag.rolling(7, min_periods=1)
        .sum()
        .where(pd.Series(history_values).notna(), UNKNOWN_VALUE)
        .to_numpy()
    )
    result["hit_rate_7"] = hit_flag.rolling(7, min_periods=1).mean().to_numpy()
    result["hit_rate_14"] = hit_flag.rolling(14, min_periods=1).mean().to_numpy()
    nonzero = history.where(history > 0)
    result["nonzero_mean_14"] = nonzero.rolling(14, min_periods=1).mean().to_numpy()

    streaks: list[float] = []
    streak = 0
    for value in history_values:
        if pd.isna(value):
            streaks.append(float(UNKNOWN_VALUE))
            streak = 0
        elif value == 0:
            streak = min(streak + 1, MAX_ZERO_STREAK)
            streaks.append(float(streak))
        else:
            streak = 0
            streaks.append(0.0)
    result["zero_streak"] = streaks
    return result


def _build_history(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if not keys:
        return _history_piece(frame, keys)
    pieces = [
        _history_piece(group, keys)
        for _, group in frame.groupby(keys, sort=False, observed=True)
    ]
    return pd.concat(pieces, ignore_index=True)


def _calendar_frame(panel: pd.DataFrame) -> pd.DataFrame:
    dates = sorted({_as_date(value) for value in panel[COL_DATE]})
    gap_map: dict[date, int] = {}
    for index, current_date in enumerate(dates):
        gap_map[current_date] = (
            (current_date - dates[index - 1]).days - 1 if index > 0 else UNKNOWN_VALUE
        )

    calendar = pd.DataFrame({COL_DATE: pd.Series(dates, dtype=object)})
    calendar["day_of_week"] = calendar[COL_DATE].map(lambda value: _as_date(value).weekday())
    calendar["is_weekend"] = (calendar["day_of_week"] >= 5).astype(int)
    calendar["day_of_month"] = calendar[COL_DATE].map(lambda value: _as_date(value).day)
    calendar["gap_hari_tutup"] = calendar[COL_DATE].map(gap_map)
    calendar["is_after_closed"] = (calendar["gap_hari_tutup"] > 0).astype(int)
    calendar["is_holiday"] = calendar[COL_DATE].map(
        lambda value: int(_as_date(value) in HOLIDAY_DATES)
    )
    calendar["is_pre_holiday"] = calendar[COL_DATE].map(
        lambda value: int(_as_date(value) + timedelta(days=1) in HOLIDAY_DATES)
    )
    calendar["is_post_holiday"] = calendar[COL_DATE].map(
        lambda value: int(_as_date(value) - timedelta(days=1) in HOLIDAY_DATES)
    )
    return calendar


def _stock_frame(panel: pd.DataFrame) -> pd.DataFrame:
    daily = (
        panel[[COL_DATE, COL_STOK_HABIS]]
        .drop_duplicates(subset=[COL_DATE], keep="last")
        .sort_values(COL_DATE)
        .copy()
    )
    daily["habis_kemarin"] = pd.to_numeric(daily[COL_STOK_HABIS], errors="coerce").shift(1)
    daily[COL_DATE] = daily[COL_DATE].map(_as_date)
    result = daily[[COL_DATE, "habis_kemarin"]].fillna(UNKNOWN_VALUE)
    return result.reset_index(drop=True)


def build_feature_frame(panel: pd.DataFrame, level: str) -> pd.DataFrame:
    """Bangun matriks fitur untuk satu level; kolom 'y' adalah target butir."""
    if panel.empty:
        raise ValueError("Panel harian kosong, tidak dapat membangun fitur.")
    frame, keys = _level_frame(panel, level)
    frame[COL_DATE] = frame[COL_DATE].map(_as_date)

    features = _build_history(frame, keys)
    features = features.merge(_calendar_frame(panel), on=COL_DATE, how="left", validate="many_to_one")
    features = features.merge(_stock_frame(panel), on=COL_DATE, how="left", validate="many_to_one")

    if level == "menu_ukuran":
        features["varian_code"] = features[COL_VARIAN].map(VARIAN_TO_CODE).fillna(UNKNOWN_VALUE)
        features["ukuran_code"] = features[COL_UKURAN].map(UKURAN_TO_CODE).fillna(UNKNOWN_VALUE)
        features["pcs_per_porsi"] = features[COL_UKURAN].map(PCS_PER_PORSI).fillna(UNKNOWN_VALUE)
    elif level == "varian":
        features["varian_code"] = features[COL_VARIAN].map(VARIAN_TO_CODE).fillna(UNKNOWN_VALUE)

    for column in feature_columns(level):
        features[column] = pd.to_numeric(features[column], errors="coerce").fillna(UNKNOWN_VALUE)

    ordered = [COL_DATE] + keys + ["y"] + feature_columns(level)
    return features[ordered].reset_index(drop=True)


def append_prediction_rows(panel: pd.DataFrame, target_date: date) -> pd.DataFrame:
    """Tambahkan baris kosong untuk hari yang akan diprediksi."""
    target_date = _as_date(target_date)
    available_variants = (
        VARIANTS
        if target_date >= GORENG_RELEASE_DATE
        else tuple(v for v in VARIANTS if v != GORENG_VARIANT)
    )
    new_rows = []
    for variant in available_variants:
        for size in SIZES:
            row = {column: np.nan for column in panel.columns}
            row[COL_DATE] = target_date
            row[COL_VARIAN] = variant
            row[COL_UKURAN] = size
            row[COL_BUTIR] = np.nan
            new_rows.append(row)
    combined = pd.concat([panel, pd.DataFrame(new_rows)], ignore_index=True)
    return _sort_panel(combined)


def compute_size_proportions_28d(panel: pd.DataFrame) -> pd.DataFrame:
    """Proporsi butir tiap ukuran per varian pada 28 hari operasional terakhir."""
    dates = sorted({_as_date(value) for value in panel[COL_DATE]})
    recent = set(dates[-PROPORTION_WINDOW:])
    subset = panel[panel[COL_DATE].map(_as_date).isin(recent)].copy()

    totals = (
        subset.groupby([COL_VARIAN, COL_UKURAN], as_index=False)[COL_BUTIR]
        .sum()
        .pivot(index=COL_VARIAN, columns=COL_UKURAN, values=COL_BUTIR)
        .reindex(index=VARIANTS, columns=SIZES)
        .fillna(0.0)
    )
    global_totals = subset.groupby(COL_UKURAN)[COL_BUTIR].sum().reindex(SIZES).fillna(0.0)
    if global_totals.sum() > 0:
        fallback = global_totals / global_totals.sum()
    else:
        fallback = pd.Series(PCS_PER_PORSI, dtype=float) / sum(PCS_PER_PORSI.values())

    rows: list[dict] = []
    for variant in VARIANTS:
        values = totals.loc[variant]
        total = values.sum()
        proportions = values / total if total > 0 else fallback
        for size in SIZES:
            rows.append(
                {
                    COL_VARIAN: variant,
                    COL_UKURAN: size,
                    "proporsi": float(proportions.loc[size]),
                }
            )
    return pd.DataFrame(rows)
