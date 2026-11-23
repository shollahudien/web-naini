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
    )
    try:
        train_model(["--outdir", str(staging)])
        set_training_state(detail="Memasang artefak model terbaru...")
        publish_training_artifacts(staging)
        load_artifacts()
        set_training_state(
            status="success",
            detail="Pelatihan selesai. Prediksi dan evaluasi memakai model terbaru.",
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
    )
    try:
        train_model_from_panel(panel, staging, ACTIVE_DATASET_PATH)
        set_training_state(detail="Memasang artefak model terbaru...")
        publish_training_artifacts(staging)
        load_artifacts()
        set_training_state(
            status="success",
            detail="Pelatihan dari panel aktif selesai. Model langsung dipakai tanpa restart.",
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
    return {
        "dataset_status": status,
        "tanggal_prediksi": next_operational_date(panel) if panel is not None else None,
        "training_status": get_training_state(),
        "model_freshness": get_model_freshness(status, metrics),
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
    return render_template("latih.html")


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
                        metrics = dataset_metrics(merged)
                        warnings = list(
                            dict.fromkeys(detail["warnings"] + merge_info["warnings"])
                        )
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
        selected_periode = request.form.get("periode", "harian").strip()
        if selected_periode not in FORECAST_PERIODS:
            flash("Periode prediksi tidak dikenali.", "danger")
            selected_periode = "harian"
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
                "Tanggal belum terisi dengan benar. Tanggal prediksi wajib diisi; pilih tanggal "
                f"setelah {tanggal_terakhir.isoformat()}, minimal {target.isoformat()}.",
                "danger",
            )
        else:
            try:
                chosen_date = date.fromisoformat(selected_date)
            except ValueError:
                flash("Format tanggal prediksi belum benar. Gunakan format YYYY-MM-DD.", "danger")
            else:
                if chosen_date <= tanggal_terakhir:
                    flash(
                        f"Tanggal prediksi harus setelah {tanggal_terakhir.isoformat()}. "
                        f"Untuk sekarang hanya tanggal {target.isoformat()} dan setelahnya yang "
                        "bisa dihitung sebagai hari pertama rentang. Tanggal yang sudah lewat "
                        "belum tersedia.",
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
