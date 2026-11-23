"""Pelatihan 3 model Random Forest, evaluasi walk-forward, dan ekspor artefak.

Dijalankan offline (Google Colab atau lokal) setelah dataset aktif tersedia:
    python train_export_colab.py --data data/active_dataset.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    pass

from core.config import (  # noqa: E402
    ACTIVE_DATASET_PATH,
    COL_BUTIR,
    COL_DATE,
    EVAL_METRICS_FILE,
    FEATURE_LABELS,
    FEATURE_VERSION,
    MODEL_FILES,
    MODELS_DIR,
    QUANTILES_FILE,
    SERVICE_LEVELS,
    UKURAN_TO_CODE,
    VARIAN_TO_CODE,
    service_key,
)
from core.features import build_feature_frame, feature_columns  # noqa: E402
from core.preprocessing import load_active_dataset, validate_workbook  # noqa: E402

DEV_DAYS = 178
HOLDOUT_DAYS = 30
FOLD_TEST_DAYS = 21
WF_TRAIN_SIZES = (73, 94, 115, 136, 157)
N_FOLDS = 5
RANDOM_STATE = 42
TSB_ALPHA = 0.2
TSB_BETA = 0.2

LEVEL_CONFIGS = {
    "menu_ukuran": {
        "n_estimators": 200,
        "candidates": [
            {"criterion": criterion, "max_depth": depth, "min_samples_leaf": leaf}
            for criterion, depth, leaf in product(
                ("squared_error", "poisson"), (6, 10), (5, 15)
            )
        ],
    },
    "varian": {
        "n_estimators": 300,
        "candidates": [
            {
                "criterion": criterion,
                "max_features": 0.6,
                "max_depth": depth,
                "min_samples_leaf": leaf,
            }
            for criterion, depth, leaf in product(
                ("squared_error", "poisson"), (3, 5), (3, 8)
            )
        ],
    },
    "adonan": {
        "n_estimators": 300,
        "candidates": [
            {
                "criterion": criterion,
                "max_features": 0.6,
                "max_depth": depth,
                "min_samples_leaf": leaf,
            }
            for criterion, depth, leaf in product(
                ("squared_error", "poisson"), (3, 5), (3, 8)
            )
        ],
    },
}


def _as_date(value: object) -> date:
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def load_panel(data_path: str | None) -> pd.DataFrame:
    if data_path:
        path = Path(data_path).expanduser()
    else:
        path = ACTIVE_DATASET_PATH
    if not path.exists():
        raise SystemExit(
            f"Dataset tidak ditemukan: {path}. Unggah Excel melalui aplikasi atau tentukan --data."
        )
    if path.suffix.lower() == ".xlsx":
        with path.open("rb") as handle:
            panel, _ = validate_workbook(handle, path.name)
        return panel
    if path == ACTIVE_DATASET_PATH:
        panel = load_active_dataset()
    else:
        try:
            panel = pd.read_parquet(path)
        except Exception:
            panel = pd.read_pickle(path)
    if panel is None or panel.empty:
        raise SystemExit("Dataset aktif kosong.")
    return panel


def make_folds(dev_dates: list[date]) -> list[tuple[list[date], list[date]]]:
    if len(dev_dates) >= WF_TRAIN_SIZES[-1] + FOLD_TEST_DAYS:
        train_sizes = list(WF_TRAIN_SIZES)
        test_size = FOLD_TEST_DAYS
    else:
        test_size = max(1, min(FOLD_TEST_DAYS, len(dev_dates) // 6))
        usable = len(dev_dates) - test_size
        train_sizes = [
            max(1, int(round(usable * (fold + 1) / (N_FOLDS + 1))))
            for fold in range(N_FOLDS)
        ]

    folds = []
    for train_length in train_sizes:
        test_start = train_length
        test_end = min(train_length + test_size, len(dev_dates))
        if test_start >= len(dev_dates) or test_end <= test_start:
            continue
        folds.append((dev_dates[:train_length], dev_dates[test_start:test_end]))
    if not folds:
        raise SystemExit("Jumlah hari operasional terlalu sedikit untuk walk-forward validation.")
    return folds


def naive_lag1_scale(train_actual: np.ndarray) -> float:
    values = np.asarray(train_actual, dtype=float)
    if values.size < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(values))))


def compute_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    train_actual: np.ndarray | None = None,
    naive_scale: float | None = None,
) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    absolute = np.abs(error)
    total_variance = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / total_variance if total_variance > 0 else 0.0
    wape = float(np.sum(absolute) / np.sum(actual)) if np.sum(actual) > 0 else 0.0
    scale = (
        float(naive_scale)
        if naive_scale is not None
        else naive_lag1_scale(train_actual if train_actual is not None else actual)
    )
    mase = float(np.mean(absolute) / scale) if scale > 0 else 0.0
    positive = actual > 0
    mape = (
        float(np.mean(absolute[positive] / actual[positive]) * 100) if positive.any() else 0.0
    )
    return {
        "MAE": round(float(np.mean(absolute)), 4),
        "RMSE": round(float(np.sqrt(np.mean(error**2))), 4),
        "R2": round(r2, 4),
        "WAPE": round(wape, 4),
        "MASE": round(mase, 4),
        "MAPE_persen": round(mape, 4),
        "Bias": round(float(np.mean(error)), 4),
    }


def fit_model(features: pd.DataFrame, target: pd.Series, params: dict, n_estimators: int):
    model = RandomForestRegressor(
        n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1, **params
    )
    model.fit(features, target)
    return model


def evaluate_candidate(
    features: pd.DataFrame,
    target: pd.Series,
    dates: np.ndarray,
    folds: list[tuple[list[date], list[date]]],
    params: dict,
    n_estimators: int,
) -> tuple[float, np.ndarray, np.ndarray, list[float]]:
    fold_scores: list[float] = []
    fold_scales: list[float] = []
    oof_actual: list[float] = []
    oof_predicted: list[float] = []
    for train_dates, test_dates in folds:
        train_mask = np.isin(dates, train_dates)
        test_mask = np.isin(dates, test_dates)
        model = fit_model(features[train_mask], target[train_mask], params, n_estimators)
        prediction = np.maximum(model.predict(features[test_mask]), 0.0)
        fold_scores.append(float(np.sqrt(np.mean((target[test_mask] - prediction) ** 2))))
        fold_scales.append(naive_lag1_scale(target[train_mask].to_numpy(dtype=float)))
        oof_actual.extend(target[test_mask].to_numpy())
        oof_predicted.extend(prediction)
    return (
        float(np.mean(fold_scores)),
        np.array(oof_actual),
        np.array(oof_predicted),
        fold_scales,
    )


def tsb_forecast(history: np.ndarray) -> float:
    """Teunter-Syntetos-Babai: y_hat = p_hat * z_hat untuk permintaan intermiten."""
    history = np.asarray(history, dtype=float)
    if history.size == 0:
        return 0.0
    hits = (history > 0).astype(float)
    probability = max(float(hits.mean()), 1e-6)
    nonzero = history[history > 0]
    quantity = float(nonzero.mean()) if nonzero.size else 0.0
    for value in history:
        observed_ratio = value / quantity if quantity > 0 else 0.0
        probability = TSB_ALPHA * probability + (1 - TSB_ALPHA) * observed_ratio
        probability = float(np.clip(probability, 1e-6, 1.0))
        if value > 0:
            quantity = TSB_BETA * quantity + (1 - TSB_BETA) * value
    return max(0.0, probability * quantity)


def baseline_forecasts(
    adonan_frame: pd.DataFrame, all_dates: list[date], holdout_dates: list[date]
) -> dict[str, np.ndarray]:
    values = dict(zip(all_dates, adonan_frame["y"].astype(float).to_numpy()))
    forecasts: dict[str, list[float]] = {
        "rata_rata_historis": [],
        "rata_rata_7_hari": [],
        "lag_1": [],
        "rata_rata_4_hari_sama": [],
        "tsb": [],
    }
    for target_date in holdout_dates:
        index = all_dates.index(target_date)
        history_dates = all_dates[:index]
        history = np.array([values[item] for item in history_dates], dtype=float)
        forecasts["rata_rata_historis"].append(float(history.mean()) if history.size else 0.0)
        forecasts["rata_rata_7_hari"].append(float(history[-7:].mean()) if history.size else 0.0)
        forecasts["lag_1"].append(float(history[-1]) if history.size else 0.0)
        same_weekday = [
            values[item] for item in history_dates if item.weekday() == target_date.weekday()
        ]
        forecasts["rata_rata_4_hari_sama"].append(
            float(np.mean(same_weekday[-4:])) if same_weekday else 0.0
        )
        forecasts["tsb"].append(tsb_forecast(history))
    return {name: np.maximum(np.asarray(items), 0.0) for name, items in forecasts.items()}


def diebold_mariano(actual: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    difference = (first - actual) ** 2 - (second - actual) ** 2
    count = len(difference)
    if count < 2:
        return {
            "statistik": 0.0,
            "p_value": 1.0,
            "keterangan_signifikansi": "Setara (p >= 0,05)",
            "interpretasi": "Data terlalu sedikit.",
        }
    variance = float(np.var(difference, ddof=1))
    statistic = (
        float(np.mean(difference) / np.sqrt(variance / count)) if variance > 0 else 0.0
    )
    p_value = float(2 * (1 - norm.cdf(abs(statistic))))
    return {
        "statistik": round(statistic, 4),
        "p_value": round(p_value, 4),
        "keterangan_signifikansi": (
            "Berbeda signifikan (p < 0,05)" if p_value < 0.05 else "Setara (p >= 0,05)"
        ),
        "interpretasi": (
            "Model RF lebih baik" if statistic < 0 else "Pembanding lebih baik"
        ),
    }


def service_simulation(
    actual: np.ndarray, forecast: np.ndarray, quantiles: dict
) -> dict:
    simulation: dict = {}
    for level in SERVICE_LEVELS:
        buffer = max(0.0, float(quantiles[service_key(level)]))
        recommended = np.ceil(np.maximum(forecast + buffer, 0.0))
        covered = recommended >= actual
        simulation[service_key(level)] = {
            "level": f"{level * 100:.0f}%",
            "proporsi_hari_tercukupi": round(float(np.mean(covered)), 4),
            "rata_rata_sisa_butir": round(float(np.mean(np.maximum(recommended - actual, 0))), 2),
            "rata_rata_kekurangan_butir": round(
                float(np.mean(np.maximum(actual - recommended, 0))), 2
            ),
        }
    return simulation


def retrain_from_panel(
    panel: pd.DataFrame,
    outdir: str | Path = MODELS_DIR,
    source: str | Path | None = None,
) -> dict:
    panel = panel.copy()
    panel[COL_DATE] = panel[COL_DATE].map(_as_date)
    panel[COL_BUTIR] = pd.to_numeric(panel[COL_BUTIR], errors="coerce").fillna(0.0)
    source_text = str(source) if source else str(ACTIVE_DATASET_PATH)

    all_dates = sorted(panel[COL_DATE].unique())
    if len(all_dates) < 20:
        raise SystemExit("Minimal 20 hari operasional diperlukan untuk pelatihan.")
    if len(all_dates) >= DEV_DAYS + HOLDOUT_DAYS:
        dev_dates = all_dates[-DEV_DAYS - HOLDOUT_DAYS : -HOLDOUT_DAYS]
        holdout_dates = all_dates[-HOLDOUT_DAYS:]
    else:
        holdout_size = max(1, min(HOLDOUT_DAYS, len(all_dates) // 5))
        dev_dates = all_dates[:-holdout_size]
        holdout_dates = all_dates[-holdout_size:]
        print(
            f"Peringatan: hanya {len(all_dates)} hari operasional. "
            f"Split otomatis: {len(dev_dates)} hari pengembangan, {holdout_size} hari hold-out."
        )

    folds = make_folds(dev_dates)
    frames = {level: build_feature_frame(panel, level) for level in MODEL_FILES}
    features = {
        level: frame[feature_columns(level)] for level, frame in frames.items()
    }
    targets = {level: frames[level]["y"].astype(float) for level in MODEL_FILES}
    date_arrays = {
        level: np.array(frames[level][COL_DATE], dtype=object) for level in MODEL_FILES
    }

    best_configs: dict = {}
    oof_results: dict = {}
    print("Mencari hiperparameter terbaik (RMSE rata-rata 5 fold)")
    for level, config in LEVEL_CONFIGS.items():
        dev_mask = np.isin(date_arrays[level], dev_dates)
        scores = []
        for params in config["candidates"]:
            mean_rmse, actual, predicted, fold_scales = evaluate_candidate(
                features[level][dev_mask].reset_index(drop=True),
                targets[level][dev_mask].reset_index(drop=True),
                date_arrays[level][dev_mask],
                folds,
                params,
                config["n_estimators"],
            )
            scores.append((mean_rmse, params, actual, predicted, fold_scales))
        scores.sort(key=lambda item: item[0])
        mean_rmse, params, actual, predicted, fold_scales = scores[0]
        best_configs[level] = {
            "params": params,
            "n_estimators": config["n_estimators"],
            "rmse_walk_forward": round(mean_rmse, 4),
        }
        oof_results[level] = (
            actual,
            predicted,
            targets[level][dev_mask].to_numpy(dtype=float),
            float(np.mean(fold_scales)),
        )
        print(f"  {level}: RMSE {mean_rmse:.2f}, parameter {params}")

    holdout_predictions: dict = {}
    holdout_metrics: dict = {}
    for level, config in LEVEL_CONFIGS.items():
        dev_mask = np.isin(date_arrays[level], dev_dates)
        test_mask = np.isin(date_arrays[level], holdout_dates)
        configuration = best_configs[level]
        model = fit_model(
            features[level][dev_mask],
            targets[level][dev_mask],
            configuration["params"],
            configuration["n_estimators"],
        )
        prediction = np.maximum(model.predict(features[level][test_mask]), 0.0)
        holdout_predictions[level] = prediction
        holdout_metrics[level] = compute_metrics(
            targets[level][test_mask], prediction, targets[level][dev_mask]
        )

    residuals = oof_results["adonan"][0] - oof_results["adonan"][1]
    quantiles: dict = {
        service_key(level): round(float(np.quantile(residuals, level)), 4)
        for level in SERVICE_LEVELS
    }
    quantiles["_meta"] = {
        "sumber": "Residual out-of-sample (aktual - prediksi) dari 5 fold walk-forward",
        "level": "adonan",
        "jumlah_residual": int(len(residuals)),
    }

    adonan_dev_mask = np.isin(date_arrays["adonan"], dev_dates)
    adonan_actual = targets["adonan"][
        np.isin(date_arrays["adonan"], holdout_dates)
    ].to_numpy()
    adonan_forecast = holdout_predictions["adonan"]
    baselines = baseline_forecasts(frames["adonan"], all_dates, holdout_dates)
    baseline_results = {
        name: compute_metrics(
            adonan_actual, prediction, targets["adonan"][adonan_dev_mask]
        )
        for name, prediction in baselines.items()
    }
    best_baseline_name = min(baseline_results, key=lambda name: baseline_results[name]["RMSE"])
    dm_results = {
        name: diebold_mariano(adonan_actual, adonan_forecast, prediction)
        for name, prediction in baselines.items()
    }
    dm_result = {
        "taraf_signifikansi": 0.05,
        "pembanding_terbaik": best_baseline_name,
        "keterangan": "Uji Diebold-Mariano satu langkah, selisih kuadrat error (HAC lag 0).",
        "hasil": dm_results,
    }

    insight_model = fit_model(
        features["adonan"],
        targets["adonan"],
        best_configs["adonan"]["params"],
        best_configs["adonan"]["n_estimators"],
    )
    insight_pairs = sorted(
        zip(features["adonan"].columns, insight_model.feature_importances_),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:5]
    model_insight = [
        {
            "fitur": str(feature),
            "label": FEATURE_LABELS.get(str(feature), str(feature)),
            "penting": round(float(importance), 4),
        }
        for feature, importance in insight_pairs
    ]

    eval_metrics = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "sumber_data": source_text,
        "jumlah_hari_operasional": len(all_dates),
        "pengembangan": {
            "hari": len(dev_dates),
            "Metode": "Walk-Forward Validation 5 fold, 21 hari uji per fold",
            "train_per_fold": list(WF_TRAIN_SIZES) if len(dev_dates) >= 178 else "proporsional",
        },
        "hold_out": {"hari": len(holdout_dates)},
        "level": {
            level: {
                "walk_forward": compute_metrics(
                    oof_results[level][0],
                    oof_results[level][1],
                    naive_scale=oof_results[level][3],
                ),
                "hold_out": holdout_metrics[level],
                "hyperparameter_terbaik": best_configs[level],
            }
            for level in MODEL_FILES
        },
        "pembanding": baseline_results,
        "fitur_aktif": {
            level: list(features[level].columns) for level in MODEL_FILES
        },
        "kuantil_residual": {
            key: value for key, value in quantiles.items() if not key.startswith("_")
        },
        "diebold_mariano": dm_result,
        "simulasi_level_layanan": service_simulation(
            adonan_actual, adonan_forecast, quantiles
        ),
        "model_insight_adonan": {
            "sumber": MODEL_FILES["adonan"],
            "jumlah_fitur": len(features["adonan"].columns),
            "top": model_insight,
        },
        "catatan_metrik": {
            "WAPE": "Σ|error| / Σaktual",
            "MASE": "MAE dibagi MAE naif lag-1 pada data latih; walk-forward memakai skala per fold",
            "MAPE_persen": "Rata-rata |error|/aktual hanya untuk aktual > 0, dalam persen",
            "Bias": "Rata-rata (prediksi - aktual), satuan butir",
            "pembagian": "30 hari operasional terakhir sebagai hold-out; hanya dipakai sekali pada evaluasi akhir.",
            "kuantil": "Penyangga dihitung dari residual out-of-sample walk-forward pada data pengembangan, bukan hold-out.",
            "diebold_mariano": "p < 0,05 berarti kinerja RF dan pembanding berbeda signifikan.",
            "simulasi": "Hold-out tingkat adonan; rekomendasi = ceil(prediksi + kuantil residual)",
        },
    }

    outdir = Path(outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    for level, filename in MODEL_FILES.items():
        configuration = best_configs[level]
        final_model = fit_model(
            features[level],
            targets[level],
            configuration["params"],
            configuration["n_estimators"],
        )
        joblib.dump(
            {
                "model": final_model,
                "features": list(features[level].columns),
                "feature_version": FEATURE_VERSION,
                "level": level,
                "encodings": {
                    "varian": VARIAN_TO_CODE,
                    "ukuran": UKURAN_TO_CODE,
                },
            },
            outdir / filename,
        )
    with (outdir / QUANTILES_FILE).open("w", encoding="utf-8") as handle:
        json.dump(quantiles, handle, indent=2, ensure_ascii=False)
    with (outdir / EVAL_METRICS_FILE).open("w", encoding="utf-8") as handle:
        json.dump(eval_metrics, handle, indent=2, ensure_ascii=False)

    print(f"Selesai. Artefak disimpan di folder {outdir}")
    return eval_metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=None,
        help="Berkas .xlsx/.parquet sumber. Kosongkan untuk memakai data/active_dataset.parquet.",
    )
    parser.add_argument(
        "--outdir",
        default=str(MODELS_DIR),
        help="Folder tujuan artefak model (default: models/).",
    )
    args = parser.parse_args(argv)
    source = str(args.data) if args.data else str(ACTIVE_DATASET_PATH)
    retrain_from_panel(load_panel(args.data), args.outdir, source)


if __name__ == "__main__":
    main()
