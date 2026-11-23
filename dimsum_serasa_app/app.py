"""Aplikasi web Flask Sistem Prediksi Penjualan Dimsum Serasa."""

from __future__ import annotations

import io
import json
import os
import shutil
import threading
import time
import uuid
from datetime import date
from pathlib import Path

import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from core.config import (
    ACTIVE_DATASET_PATH,
    COL_DATE,
    COL_JUMLAH,
    DATA_DIR,
    FORECAST_HISTORY_PATH,
    DEFAULT_SERVICE_LEVEL,
    EVAL_METRICS_FILE,
    FEATURE_LABELS,
    FORECAST_PERIODS,
    MODEL_FILES,
    MODELS_DIR,
    QUANTILES_FILE,
    SERVICE_LEVELS,
    service_key,
)
from core.preprocessing import (
    ValidationError,
    build_filled_template_workbook,
    build_template_workbook,
    dataset_metrics,
    get_dataset_status,
    load_active_dataset,
    merge_active_panels,
    next_operational_date,
    recent_transactions,
    save_active_dataset,
    summary_by_variant,
    validate_workbook_detailed,
)
from core.forecast_tracker import (
    match_forecast_history,
    record_forecast_range,
    summarize_forecast_history,
)
from core.recommender import (
    ModelNotAvailableError,
    build_scenarios,
    feature_importance_insight,
    load_artifacts,
    predict_next,
    predict_range,
    variant_strategies,
)
from train_export_colab import main as train_model
from train_export_colab import retrain_from_panel as train_model_from_panel

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("DIMSUM_SECRET_KEY", "dimsum-serasa-dev-key")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

MONTH_NAMES = (
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
)


def load_eval_metrics() -> dict:
    path = MODELS_DIR / EVAL_METRICS_FILE
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def get_model_freshness(status: dict | None, metrics: dict) -> dict:
    if not metrics:
        return {"label": "belum ada", "segar": False}
    generated = str(metrics.get("generated_at", ""))[:10]
    last_data = str(status.get("tanggal_akhir", ""))[:10] if status else ""
    if generated and last_data and generated < last_data:
        return {"label": "perlu latih ulang", "segar": False}
    return {"label": "segar", "segar": True}


def active_dataset_or_none() -> pd.DataFrame | None:
    try:
        return load_active_dataset()
    except ValidationError:
        return None


def normalize_upload_mode(value: str | None) -> str:
    return "replace" if str(value or "").strip().lower() == "replace" else "append"


def store_upload_result(ok: bool, errors: list[str], warnings: list[str], mode: str, **extra):
    payload = {
        "ok": bool(ok),
        "errors": list(dict.fromkeys(errors)),
        "warnings": list(dict.fromkeys(warnings)),
        "mode": mode,
        "mode_label": "Gabung" if mode == "append" else "Ganti",
    }
    payload.update(extra)
    session["upload_result"] = payload


def to_template_records(value: object) -> object:
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    if isinstance(value, dict):
        return {key: to_template_records(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_template_records(item) for item in value]
    return value


def reset_targets() -> list[Path]:
    artifacts = [*MODEL_FILES.values(), QUANTILES_FILE, EVAL_METRICS_FILE]
    return [
        ACTIVE_DATASET_PATH,
        FORECAST_HISTORY_PATH,
        *(MODELS_DIR / name for name in artifacts),
    ]


MODEL_ARCHIVE_DIR = MODELS_DIR / "archive"
DATA_SNAPSHOT_DIR = DATA_DIR / "snapshots"
MAX_ARCHIVES = 20
MAX_SNAPSHOTS = 30
AUTO_RETRAIN_NEW_DAYS = 1
DRIFT_ABS_THRESHOLD = 40.0


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if pd.notna(number) else default


def snapshot_active_dataset(reason: str = "upload") -> Path | None:
    if not ACTIVE_DATASET_PATH.exists():
        return None
    DATA_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = DATA_SNAPSHOT_DIR / f"dataset_{stamp}_{reason}_{uuid.uuid4().hex[:6]}.parquet"
    shutil.copy2(ACTIVE_DATASET_PATH, target)
    snapshots = sorted(DATA_SNAPSHOT_DIR.glob("dataset_*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in snapshots[MAX_SNAPSHOTS:]:
        old.unlink(missing_ok=True)
    return target


def archive_current_model_artifacts(reason: str = "pre_retrain") -> Path | None:
    existing = [MODELS_DIR / name for name in TRAINING_ARTIFACTS if (MODELS_DIR / name).exists()]
    if not existing:
        return None
    MODEL_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    archive_dir = MODEL_ARCHIVE_DIR / f"{stamp}_{reason}_{uuid.uuid4().hex[:6]}"
    archive_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, object] = {
        "archived_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "reason": reason,
        "files": [],
    }
    for path in existing:
        shutil.copy2(path, archive_dir / path.name)
        manifest["files"].append({"name": path.name, "size": path.stat().st_size})
    metrics = load_eval_metrics()
    if metrics:
        manifest["generated_at"] = metrics.get("generated_at")
        manifest["rmse_adonan_holdout"] = (
            metrics.get("level", {}).get("adonan", {}).get("hold_out", {}).get("RMSE")
        )
    with (archive_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    archives = sorted([p for p in MODEL_ARCHIVE_DIR.iterdir() if p.is_dir()], reverse=True)
    for old in archives[MAX_ARCHIVES:]:
        shutil.rmtree(old, ignore_errors=True)
    return archive_dir


def evaluate_candidate_artifacts(staging: Path) -> dict:
    current = load_eval_metrics()
    candidate_path = staging / EVAL_METRICS_FILE
    try:
        with candidate_path.open("r", encoding="utf-8") as handle:
            candidate = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {"accepted": True, "reason": "Metrik kandidat tidak terbaca; publish diteruskan."}
    cur_rmse = _safe_float(
        current.get("level", {}).get("adonan", {}).get("hold_out", {}).get("RMSE"), float("nan")
    )
    new_rmse = _safe_float(
        candidate.get("level", {}).get("adonan", {}).get("hold_out", {}).get("RMSE"), float("nan")
    )
    if pd.isna(cur_rmse) or pd.isna(new_rmse):
        return {"accepted": True, "reason": "Tidak ada metrik pembanding; kandidat diterima.", "candidate_rmse": new_rmse}
    limit = max(cur_rmse * 1.15, cur_rmse + 5.0)
    accepted = new_rmse <= limit
    reason = (
        f"RMSE hold-out adonan kandidat {new_rmse:.4f} <= batas {limit:.4f} (aktif {cur_rmse:.4f})."
        if accepted
        else f"RMSE hold-out adonan kandidat {new_rmse:.4f} melebihi batas {limit:.4f} (aktif {cur_rmse:.4f}); model lama dipertahankan."
    )
    return {"accepted": accepted, "reason": reason, "current_rmse": cur_rmse, "candidate_rmse": new_rmse}


def get_drift_status(panel: pd.DataFrame | None) -> dict:
    rows = match_forecast_history(panel) if panel is not None else []
    matched = [r for r in rows if r.get("aktual_butir") is not None and r.get("selisih_butir") is not None]
    recent = matched[-14:]
    if not recent:
        return {"level": "unknown", "message": "Belum ada riwayat prediksi yang tercocok dengan aktual.", "matched": 0}
    mae = sum(abs(_safe_float(r.get("selisih_butir"))) for r in recent) / len(recent)
    high = mae >= DRIFT_ABS_THRESHOLD
    return {
        "level": "warning" if high else "ok",
        "message": (
            f"Rata-rata selisih absolut {mae:.1f} butir pada {len(recent)} prediksi tercocok terakhir; pertimbangkan latih ulang."
            if high
            else f"Rata-rata selisih absolut {mae:.1f} butir pada {len(recent)} prediksi tercocok terakhir."
        ),
        "matched": len(recent),
        "mae": round(mae, 2),
    }


def get_auto_retrain_status(status: dict | None, metrics: dict, drift: dict) -> dict:
    if not status:
        return {"needed": False, "reason": "Belum ada dataset aktif.", "new_days": 0}
    generated = str(metrics.get("generated_at", ""))[:10] if metrics else ""
    last_data = str(status.get("tanggal_akhir", ""))[:10]
    new_days = 0
    if generated and last_data and last_data > generated:
        try:
            dates = pd.date_range(start=generated, end=last_data, freq="D")
            new_days = max(0, len(dates) - 1)
        except Exception:
            new_days = 1
    elif not generated:
        new_days = int(status.get("hari_operasional", 0))
    needed = new_days >= AUTO_RETRAIN_NEW_DAYS or drift.get("level") == "warning" or not metrics
    if not metrics:
        reason = "Model belum dilatih."
    elif drift.get("level") == "warning":
        reason = drift["message"]
    elif new_days >= AUTO_RETRAIN_NEW_DAYS:
        reason = f"Ada {new_days} hari data baru sejak pelatihan terakhir; disarankan latih ulang."
    else:
        reason = "Model masih segar terhadap data aktif."
    return {"needed": needed, "reason": reason, "new_days": new_days}


TRAINING_ARTIFACTS = [*MODEL_FILES.values(), QUANTILES_FILE, EVAL_METRICS_FILE]
training_control_lock = threading.Lock()
training_state_lock = threading.Lock()
training_state = {
    "status": "idle",
    "detail": "Model siap digunakan.",
    "started": "-",
    "finished": "-",
    "durasi": "-",
    "error": None,
    "archive": None,
    "gate": None,
}


def get_training_state() -> dict:
    with training_state_lock:
        return dict(training_state)


def set_training_state(**changes: object) -> None:
    with training_state_lock:
        training_state.update(changes)


def publish_training_artifacts(staging: Path) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename in TRAINING_ARTIFACTS:
        source = staging / filename
        if not source.exists():
            raise RuntimeError(f"Artefak {filename} tidak dihasilkan pelatihan.")
        os.replace(source, MODELS_DIR / filename)


def run_training_job(staging: Path) -> None:
    started = time.time()
    set_training_state(
        status="running",
        detail="Melatih 3 model Random Forest dan menghitung evaluasi...",
        started=time.strftime("%H:%M:%S"),
        finished="-",
        durasi="-",
        error=None,
        archive=None,
        gate=None,
    )
    try:
        train_model(["--outdir", str(staging)])
        gate = evaluate_candidate_artifacts(staging)
        set_training_state(gate=gate["reason"])
        if not gate.get("accepted"):
            set_training_state(
                status="warning",
                detail="Kandidat model ditolak oleh gate evaluasi. Model lama dipertahankan.",
                finished=time.strftime("%H:%M:%S"),
                durasi=f"{time.time() - started:.0f} detik",
            )
            return
        archive = archive_current_model_artifacts("pre_retrain")
        set_training_state(detail="Memasang artefak model terbaru...", archive=str(archive) if archive else None)
        publish_training_artifacts(staging)
        load_artifacts()
        set_training_state(
            status="success",
            detail=f"Pelatihan selesai. {gate['reason']}",
            finished=time.strftime("%H:%M:%S"),
            durasi=f"{time.time() - started:.0f} detik",
        )
    except (Exception, SystemExit) as exc:
        set_training_state(
            status="error",
            detail="Pelatihan gagal. Periksa pesan di bawah ini.",
            finished=time.strftime("%H:%M:%S"),
            durasi=f"{time.time() - started:.0f} detik",
            error=str(exc),
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        training_control_lock.release()


def run_panel_training_job(staging: Path, panel: pd.DataFrame) -> None:
    started = time.time()
    set_training_state(
        status="running",
        detail="Melatih ulang 3 model dari panel data aktif...",
        started=time.strftime("%H:%M:%S"),
        finished="-",
        durasi="-",
        error=None,
        archive=None,
        gate=None,
    )
    try:
        train_model_from_panel(panel, staging, ACTIVE_DATASET_PATH)
        gate = evaluate_candidate_artifacts(staging)
        set_training_state(gate=gate["reason"])
        if not gate.get("accepted"):
            set_training_state(
                status="warning",
                detail="Kandidat model ditolak oleh gate evaluasi. Model lama dipertahankan.",
                finished=time.strftime("%H:%M:%S"),
                durasi=f"{time.time() - started:.0f} detik",
            )
            return
        archive = archive_current_model_artifacts("pre_retrain_panel")
        set_training_state(detail="Memasang artefak model terbaru...", archive=str(archive) if archive else None)
        publish_training_artifacts(staging)
        load_artifacts()
        set_training_state(
            status="success",
            detail=f"Pelatihan dari panel aktif selesai. {gate['reason']}",
            finished=time.strftime("%H:%M:%S"),
            durasi=f"{time.time() - started:.0f} detik",
        )
    except (Exception, SystemExit) as exc:
        set_training_state(
            status="error",
            detail="Pelatihan gagal. Periksa pesan di bawah ini.",
            finished=time.strftime("%H:%M:%S"),
            durasi=f"{time.time() - started:.0f} detik",
            error=str(exc),
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        training_control_lock.release()


@app.template_filter("angka")
def angka(value: object) -> str:
    try:
        return f"{float(value):,.0f}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


@app.template_filter("desimal")
def desimal(value: object) -> str:
    try:
        return f"{float(value):,.1f}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


@app.template_filter("persen")
def persen(value: object) -> str:
    try:
        return f"{float(value):.1f}".replace(".", ",")
    except (TypeError, ValueError):
        return "-"


@app.template_filter("tanggal_indo")
def tanggal_indo(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            return value
    return f"{value.day} {MONTH_NAMES[value.month - 1]} {value.year}"


@app.context_processor
def inject_dataset_status() -> dict:
    try:
        panel = load_active_dataset()
    except ValidationError:
        panel = None
    status = get_dataset_status(panel)
    metrics = load_eval_metrics()
    drift = get_drift_status(panel)
    auto_status = get_auto_retrain_status(status, metrics, drift)
    return {
        "dataset_status": status,
        "tanggal_prediksi": next_operational_date(panel) if panel is not None else None,
        "training_status": get_training_state(),
        "model_freshness": get_model_freshness(status, metrics),
        "drift_status": drift,
        "auto_retrain_status": auto_status,
    }


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):
    message = "Ukuran berkas terlalu besar. Maksimal 16 MB."
    default_mode = "append" if active_dataset_or_none() is not None else "replace"
    store_upload_result(False, [message], [], default_mode)
    flash(message, "danger")
    return redirect(url_for("upload"))


@app.get("/latih")
def latih():
    panel = active_dataset_or_none()
    status = get_dataset_status(panel)
    metrics = load_eval_metrics()
    drift = get_drift_status(panel)
    auto_status = get_auto_retrain_status(status, metrics, drift)
    archives = sorted([p for p in MODEL_ARCHIVE_DIR.iterdir() if p.is_dir()], reverse=True)[:5] if MODEL_ARCHIVE_DIR.exists() else []
    snapshots = sorted(DATA_SNAPSHOT_DIR.glob("dataset_*.parquet"), reverse=True)[:5] if DATA_SNAPSHOT_DIR.exists() else []
    return render_template(
        "latih.html",
        drift_status=drift,
        auto_retrain_status=auto_status,
        model_archives=[p.name for p in archives],
        dataset_snapshots=[p.name for p in snapshots],
    )


@app.post("/latih-ulang")
def latih_ulang():
    if not training_control_lock.acquire(blocking=False):
        flash("Pelatihan model masih berjalan. Tunggu hingga selesai, ya.", "info")
        return redirect(url_for("latih"))

    panel = load_active_dataset()
    jumlah_hari = int(panel[COL_DATE].nunique()) if panel is not None else 0
    if jumlah_hari < 20:
        training_control_lock.release()
        flash(
            f"Minimal 20 hari operasional diperlukan untuk melatih model. Data aktif: {jumlah_hari} hari.",
            "warning",
        )
        return redirect(url_for("latih"))

    staging = MODELS_DIR / f".staging_{uuid.uuid4().hex[:8]}"
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        staging.mkdir(parents=True, exist_ok=False)
        thread = threading.Thread(
            target=run_training_job, args=(staging,), daemon=True, name="training-job"
        )
        thread.start()
    except Exception:
        training_control_lock.release()
        shutil.rmtree(staging, ignore_errors=True)
        app.logger.exception("Gagal memulai pelatihan model")
        flash("Pelatihan gagal dimulai. Coba lagi beberapa saat.", "danger")
        return redirect(url_for("latih"))

    flash(
        f"Pelatihan 3 model dimulai dari {jumlah_hari} hari operasional. "
        "Pantau progres pada view Latih Model.",
        "success",
    )
    return redirect(url_for("latih"))


@app.post("/retrain")
def retrain():
    if not training_control_lock.acquire(blocking=False):
        flash("Pelatihan model masih berjalan. Tunggu hingga selesai, ya.", "info")
        return redirect(url_for("latih"))

    panel = load_active_dataset()
    jumlah_hari = int(panel[COL_DATE].nunique()) if panel is not None else 0
    if jumlah_hari < 20 or panel is None:
        training_control_lock.release()
        flash(
            f"Minimal 20 hari operasional diperlukan untuk melatih model. Data aktif: {jumlah_hari} hari.",
            "warning",
        )
        return redirect(url_for("latih"))

    staging = MODELS_DIR / f".staging_{uuid.uuid4().hex[:8]}"
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        staging.mkdir(parents=True, exist_ok=False)
        thread = threading.Thread(
            target=run_panel_training_job,
            args=(staging, panel),
            daemon=True,
            name="panel-training-job",
        )
        thread.start()
    except Exception:
        training_control_lock.release()
        shutil.rmtree(staging, ignore_errors=True)
        app.logger.exception("Gagal memulai pelatihan dari panel aktif")
        flash("Pelatihan gagal dimulai. Coba lagi beberapa saat.", "danger")
        return redirect(url_for("latih"))

    flash(
        f"Pelatihan 3 model dari {jumlah_hari} hari data aktif dimulai. "
        "Model, kuantil, dan evaluasi akan diperbarui tanpa restart.",
        "success",
    )
    return redirect(url_for("latih"))


@app.get("/status-latih")
def status_latih():
    return jsonify(get_training_state())


@app.post("/retrain-auto")
def retrain_auto():
    panel = active_dataset_or_none()
    status = get_dataset_status(panel)
    metrics = load_eval_metrics()
    drift = get_drift_status(panel)
    auto_status = get_auto_retrain_status(status, metrics, drift)
    if not auto_status.get("needed"):
        flash("Model masih segar; retrain otomatis tidak diperlukan.", "info")
        return redirect(url_for("latih"))
    return retrain()


@app.get("/dashboard")
def dashboard():
    panel = load_active_dataset()
    status = get_dataset_status(panel)
    metrics = load_eval_metrics()
    total_porsi = 0.0
    total_butir = 0.0
    prioritas_varian = []
    if panel is not None:
        summary = summary_by_variant(panel)
        total_porsi = float(summary["total_porsi"].sum())
        total_butir = float(summary["total_butir"].sum())
        strategi = variant_strategies(panel)
        prioritas_varian = [
            {
                "Varian": str(item.Varian),
                "total_butir": float(item.total_butir),
                "persentase": float(item.persentase),
                "label": strategi.get(str(item.Varian), {}).get("label", "-"),
                "tone": strategi.get(str(item.Varian), {}).get("tone", "primary"),
            }
            for item in summary.itertuples(index=False)
        ]
        prioritas_varian.sort(key=lambda item: item["total_butir"], reverse=True)
        prioritas_varian = prioritas_varian[:3]
    simulasi = metrics.get("simulasi_level_layanan", {}).get(
        str(DEFAULT_SERVICE_LEVEL), {}
    ) or {}
    return render_template(
        "dashboard.html",
        status=status,
        metrics=metrics,
        model_tersedia=bool(metrics),
        simulasi=simulasi,
        total_porsi=total_porsi,
        total_butir=total_butir,
        prioritas_varian=prioritas_varian,
    )


@app.route("/", methods=["GET", "POST"])
def upload():
    active = active_dataset_or_none()
    default_mode = "append" if active is not None else "replace"

    if request.method == "POST":
        mode = normalize_upload_mode(request.form.get("upload_mode", default_mode))
        errors: list[str] = []
        filename = ""
        uploaded = request.files.get("file")

        if uploaded is None or not uploaded.filename:
            errors.append("Pilih berkas Excel (.xlsx) terlebih dahulu.")
        else:
            filename = secure_filename(uploaded.filename)
            if not filename.lower().endswith(".xlsx"):
                errors.append("Hanya berkas berekstensi .xlsx yang diterima.")
            else:
                payload = uploaded.read()
                if not payload:
                    errors.append("Berkas kosong. Pilih berkas Excel .xlsx yang berisi data.")
                else:
                    try:
                        panel, detail = validate_workbook_detailed(
                            io.BytesIO(payload), filename
                        )
                        merged, merge_info = merge_active_panels(active, panel, mode)
                        save_active_dataset(merged)
                        snapshot_path = snapshot_active_dataset(f"upload_{mode}")
                        metrics = dataset_metrics(merged)
                        warnings = list(
                            dict.fromkeys(detail["warnings"] + merge_info["warnings"])
                        )
                        if snapshot_path:
                            warnings.append(f"Snapshot dataset disimpan: {snapshot_path.name}.")
                        valid_rows = int(
                            (
                                pd.to_numeric(panel[COL_JUMLAH], errors="coerce").fillna(0)
                                > 0
                            ).sum()
                        )
                        riwayat = match_forecast_history(merged)
                        cocok = sum(
                            1 for row in riwayat if row.get("aktual_butir") is not None
                        )
                        store_upload_result(
                            True,
                            [],
                            warnings,
                            mode,
                            filename=filename,
                            source_rows=detail["source_rows"],
                            valid_rows=valid_rows,
                            duplicates=detail["duplicates"],
                            tanggal_diperbarui=merge_info["tanggal_diperbarui"],
                            tanggal_ditambahkan=merge_info["tanggal_ditambahkan"],
                            total_hari=int(metrics["hari_operasional"]) if metrics else 0,
                            cocok=cocok,
                        )
                        flash(
                            "Data berhasil divalidasi dan disimpan. "
                            f"{int(metrics['hari_operasional']) if metrics else 0} hari operasional siap digunakan.",
                            "success",
                        )
                        if mode == "append":
                            flash(
                                "Mode Gabung dipakai: "
                                f"{merge_info['tanggal_diperbarui']} tanggal diperbarui, "
                                f"{merge_info['tanggal_ditambahkan']} tanggal ditambahkan, "
                                f"{merge_info['tanggal_dipertahankan']} tanggal lama dipertahankan.",
                                "info",
                            )
                        else:
                            flash(
                                "Mode Ganti dipakai: seluruh data aktif ditimpa oleh berkas ini.",
                                "info",
                            )
                        flash(
                            "Buka view Latih Model agar ketiga model AI memakai data terbaru.",
                            "info",
                        )
                        if cocok:
                            flash(
                                f"{cocok} tanggal pada Riwayat Prediksi sudah dicocokkan dengan data aktif.",
                                "success",
                            )
                        for warning in warnings:
                            flash(warning, "warning")
                        return redirect(url_for("upload"))
                    except ValidationError as exc:
                        errors.append(str(exc))
                    except Exception:
                        app.logger.exception("Gagal memproses berkas unggahan")
                        errors.append("Berkas gagal diproses. Periksa kembali format Excel Anda.")

        store_upload_result(False, errors, [], mode, filename=filename)
        for error in errors:
            flash(error, "danger")
        return redirect(url_for("upload"))

    result = session.pop("upload_result", None)
    return render_template(
        "upload.html",
        upload_result=result,
        upload_metrics=dataset_metrics(active),
        preview_rows=recent_transactions(active, 10),
        upload_mode_default=normalize_upload_mode(request.args.get("mode", default_mode)),
    )


@app.route("/unduh-template", endpoint="unduh_template")
@app.route("/download-template", endpoint="download_template")
def download_template():
    return send_file(
        build_template_workbook(),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="template_dimsum_serasa.xlsx",
    )


@app.route("/unduh-template-terisi", endpoint="unduh_template_terisi")
@app.route("/download-template-terisi", endpoint="download_template_terisi")
def download_filled_template():
    return send_file(
        build_filled_template_workbook(),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="template_terisi_otomatis.xlsx",
    )


@app.route("/prediksi", methods=["GET", "POST"])
def prediksi():
    metrics = load_eval_metrics()
    dampak_layanan = metrics.get("simulasi_level_layanan", {}) or {}
    model_insight = feature_importance_insight(metrics)
    artifact_files = [*MODEL_FILES.values(), QUANTILES_FILE, EVAL_METRICS_FILE]
    model_tersedia = all((MODELS_DIR / name).exists() for name in artifact_files)
    model_error = ""

    try:
        panel = load_active_dataset()
    except ValidationError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("upload"))
    if panel is None or panel.empty:
        flash("Unggah data penjualan terlebih dahulu sebelum melakukan prediksi.", "warning")
        return redirect(url_for("upload"))
    riwayat = match_forecast_history(panel)

    target = next_operational_date(panel)
    tanggal_terakhir = max(pd.Timestamp(value).date() for value in panel[COL_DATE])
    results = None
    rentang = None
    ringkasan = None
    harian = []
    per_menu = []
    per_varian = []
    selected_date = target.isoformat()
    selected_level = DEFAULT_SERVICE_LEVEL
    selected_periode = "harian"

    if request.method == "POST":
        selected_date = (
            request.form.get("tanggal_prediksi", "").strip()
            or request.form.get("tanggal", "").strip()
        )
        # Batasan Masalah Poin 6: prediksi dikunci 1 hari operasional ke depan (t+1)
        selected_periode = "harian"
        if request.form.get("periode", "harian").strip() not in FORECAST_PERIODS:
            flash("Periode prediksi dikunci ke 1 hari operasional ke depan (t+1).", "warning")
        level_text = (
            request.form.get("service_level", "").strip()
            or request.form.get("level_layanan", "").strip()
            or str(DEFAULT_SERVICE_LEVEL)
        )
        level_valid = True
        try:
            selected_level = float(level_text)
        except (TypeError, ValueError):
            flash("Level layanan tidak valid. Pilih salah satu opsi yang tersedia.", "danger")
            selected_level = DEFAULT_SERVICE_LEVEL
            level_valid = False
        else:
            if selected_level not in SERVICE_LEVELS:
                flash("Level layanan tidak dikenali. Pilih salah satu opsi yang tersedia.", "danger")
                selected_level = DEFAULT_SERVICE_LEVEL
                level_valid = False

        date_valid = False
        if not selected_date:
            flash(
                "Tanggal belum terisi dengan benar. Pilih tanggal prediksi "
                f"{target.isoformat()} (1 hari operasional setelah {tanggal_terakhir.isoformat()}).",
                "danger",
            )
        else:
            try:
                chosen_date = date.fromisoformat(selected_date)
            except ValueError:
                flash("Format tanggal prediksi belum benar. Gunakan format YYYY-MM-DD.", "danger")
            else:
                if chosen_date != target:
                    flash(
                        f"Prediksi dikunci untuk 1 hari operasional ke depan (t+1). "
                        f"Pilih tanggal {target.isoformat()} (setelah hari operasional terakhir "
                        f"{tanggal_terakhir.isoformat()}).",
                        "danger",
                    )
                else:
                    date_valid = True

        if date_valid and level_valid:
            try:
                payload = predict_range(panel, chosen_date, selected_level, selected_periode)
                results = to_template_records(payload["results"])
                rentang = {
                    key: payload[key]
                    for key in (
                        "periode",
                        "label_periode",
                        "tanggal_mulai",
                        "tanggal_akhir",
                        "jumlah_hari",
                    )
                }
                ringkasan = to_template_records(payload["ringkasan"])
                harian = to_template_records(payload["harian"])
                per_menu = to_template_records(payload["per_menu"])
                per_varian = to_template_records(payload["per_varian"])
                riwayat = record_forecast_range(payload, panel)
            except ModelNotAvailableError as exc:
                model_error = str(exc)
                flash(str(exc), "info")
            except ValidationError as exc:
                flash(str(exc), "danger")

    skenario = build_scenarios(results["perbandingan"], dampak_layanan) if results else []
    return render_template(
        "prediksi.html",
        results=results,
        rentang=rentang,
        ringkasan=ringkasan,
        harian=harian,
        per_menu=per_menu,
        per_varian=per_varian,
        selected_periode=selected_periode,
        period_options=FORECAST_PERIODS,
        target_date=target,
        tanggal_terakhir=tanggal_terakhir,
        selected_date=selected_date,
        selected_level=selected_level,
        service_levels=SERVICE_LEVELS,
        dampak_layanan=dampak_layanan,
        dampak_aktif=dampak_layanan.get(service_key(selected_level)) or {},
        skenario=skenario,
        model_insight=model_insight,
        model_tersedia=model_tersedia,
        model_error=model_error,
        rekomendasi_butir=results["rekomendasi_butir"] if results else 0,
        smart_context=results["smart_context"] if results else None,
        feature_labels=FEATURE_LABELS,
        forecast_history=riwayat,
        forecast_summary=summarize_forecast_history(riwayat),
    )


@app.route("/ringkasan")
def ringkasan():
    panel = load_active_dataset()
    if panel is None:
        flash("Unggah data penjualan terlebih dahulu untuk melihat ringkasan.", "warning")
        return redirect(url_for("upload"))
    summary = summary_by_variant(panel)
    records = [
        {
            "Varian": str(item.Varian),
            "total_porsi": float(item.total_porsi),
            "total_butir": float(item.total_butir),
            "persentase": float(item.persentase),
        }
        for item in summary.itertuples(index=False)
    ]
    best_variant = max(records, key=lambda item: item["total_butir"]) if records else None
    worst_variant = min(records, key=lambda item: item["total_butir"]) if records else None
    max_butir = max((item["total_butir"] for item in records), default=0.0)
    strategi = variant_strategies(panel)
    return render_template(
        "ringkasan.html",
        records=records,
        best_variant=best_variant,
        worst_variant=worst_variant,
        max_butir=max_butir,
        strategi=strategi,
        total_porsi=float(summary["total_porsi"].sum()),
        total_butir=float(summary["total_butir"].sum()),
    )


@app.route("/evaluasi")
def evaluasi():
    metrics = None
    if not (MODELS_DIR / EVAL_METRICS_FILE).exists():
        flash(
            "Ringkasan evaluasi belum tersedia. Jalankan `python train_export_colab.py` "
            "terlebih dahulu.",
            "info",
        )
    else:
        metrics = load_eval_metrics()
        if not metrics:
            flash("File evaluasi rusak. Latih ulang model untuk memperbaruinya.", "warning")
    insight = (metrics or {}).get("model_insight_adonan", {}) or {}
    return render_template(
        "evaluasi.html",
        metrics=metrics,
        fitur_aktif=(metrics.get("fitur_aktif", {}) or {}) if metrics else {},
        feature_labels=FEATURE_LABELS,
        model_insight=insight.get("top", []) or [],
    )


@app.route("/reset", methods=["GET", "POST"])
def reset():
    targets = reset_targets()
    if request.method == "POST":
        removed = sum(1 for target in targets if target.exists())
        for target in targets:
            target.unlink(missing_ok=True)
        flash(
            f"Reset selesai. {removed} berkas dihapus. Dataset aktif dan seluruh model "
            "kembali ke kondisi awal. Silakan unggah data lagi.",
            "success",
        )
        return redirect(url_for("upload"))

    items = [
        {
            "nama": target.name,
            "folder": target.parent.name,
            "ada": target.exists(),
            "ukuran": target.stat().st_size if target.exists() else 0,
        }
        for target in targets
    ]
    return render_template("reset.html", items=items)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
