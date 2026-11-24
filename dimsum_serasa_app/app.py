from datetime import timedelta
from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for
import hmac
import os
import secrets
import shutil
import tempfile
import threading
import uuid
from urllib.parse import urlsplit
import pandas as pd
from werkzeug.security import check_password_hash
from core.preprocessing import (
    backup_active_dataset,
    baca_dan_validasi_excel,
    delete_manual_day,
    unduh_template,
    export_active_excel,
)
from core.config import (
    VARIAN_TO_CODE,
    UKURAN_TO_CODE,
    PCS_PER_PORSI,
    DATA_PATH,
    ACTIVE_DATASET_PATH,
    FEATURE_VERSION,
    MAX_UPLOAD_SIZE_BYTES,
    MODELS_DIR,
)
import json

app = Flask(__name__)
APP_ENV = os.environ.get("APP_ENV", "development").strip().lower()
SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
if not SECRET_KEY:
    if APP_ENV == "production":
        raise RuntimeError("FLASK_SECRET_KEY wajib diatur saat APP_ENV=production.")
    SECRET_KEY = secrets.token_urlsafe(32)

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "")
ADMIN_PASSWORD_HASH = os.environ.get("ADMIN_PASSWORD_HASH", "")
if not ADMIN_USERNAME or not ADMIN_PASSWORD_HASH:
    raise RuntimeError("ADMIN_USERNAME dan ADMIN_PASSWORD_HASH wajib diatur.")

app.secret_key = SECRET_KEY
app.config.update(
    MAX_CONTENT_LENGTH=MAX_UPLOAD_SIZE_BYTES + 1024 * 1024,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=APP_ENV == "production",
)
TRAINING_LOCK = threading.Lock()
TRAINING_STATE = {
    "running": False,
    "progress_percent": 0,
    "message": "Belum ada proses pelatihan.",
    "error": None,
}
TRAINING_ARTIFACTS = (
    "rf_menu_ukuran.joblib",
    "rf_varian.joblib",
    "rf_adonan.joblib",
    "quantiles.json",
    "eval_metrics.json",
    "training_metadata.json",
)

# Pastikan direktori ada
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(app.root_path, "templates"), exist_ok=True)


def csrf_token():
    token = session.get("csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def require_admin_and_csrf():
    if request.endpoint not in {"login", "static"} and not session.get("admin_authenticated"):
        if request.method != "GET" or request.endpoint == "status_latih":
            return jsonify({"error": "Login admin diperlukan."}), 401
        return redirect(url_for("login", next=request.full_path))

    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        expected = session.get("csrf_token")
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        if (
            not isinstance(expected, str)
            or not isinstance(supplied, str)
            or not hmac.compare_digest(expected, supplied)
        ):
            return jsonify({"error": "Token keamanan tidak valid. Muat ulang halaman."}), 403


def _safe_local_redirect(target):
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return None
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc:
        return None
    return target


@app.route("/login", methods=["GET", "POST"])
def login():
    next_url = request.values.get("next", "")
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        username_valid = hmac.compare_digest(username, ADMIN_USERNAME)
        password_valid = check_password_hash(ADMIN_PASSWORD_HASH, password)
        if not (username_valid and password_valid):
            return (
                render_template(
                    "login.html",
                    next_url=next_url,
                    error="Nama pengguna atau kata sandi tidak valid.",
                ),
                401,
            )

        session.clear()
        session.permanent = True
        session["admin_authenticated"] = True
        return redirect(_safe_local_redirect(next_url) or url_for("index"))

    if session.get("admin_authenticated"):
        return redirect(_safe_local_redirect(next_url) or url_for("index"))
    return render_template("login.html", next_url=next_url, error=None)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.errorhandler(413)
def request_too_large(error):
    return (
        jsonify({"error": f"Permintaan terlalu besar: {error.description}"}),
        413,
    )


def dataset_statistics(panel):
    if panel.empty:
        return {"pesan": "Data kosong setelah validasi"}

    daily_stockouts = panel.groupby("Tanggal")["stok_habis"].first()
    variant_totals = panel.groupby("Varian")["Jumlah_Butir"].sum()
    return {
        "hari_operasional": int(panel["Tanggal"].nunique()),
        "rentang_tanggal": f"{panel['Tanggal'].min():%Y-%m-%d} – {panel['Tanggal'].max():%Y-%m-%d}",
        "kombinasi": panel.groupby(["Varian", "Ukuran"]).ngroups,
        "total_porsi": int(panel["Jumlah"].sum()),
        "total_butir": int(panel["Jumlah_Butir"].sum()),
        "hari_stok_habis": int((daily_stockouts == 1).sum()),
        "varian_terlaris": variant_totals.idxmax(),
        "varian_terendah": variant_totals.idxmin(),
    }


@app.route("/")
def index():
    panel_stats = {}
    if os.path.exists(ACTIVE_DATASET_PATH):
        panel_stats = dataset_statistics(pd.read_parquet(ACTIVE_DATASET_PATH))
    return render_template("upload.html", dataset_stats=panel_stats)


@app.route("/unduh-template", methods=["GET"])
def download_template():
    """Endpoint menghasilkan template .xlsx 2 sheet (Penjualan & Produksi)."""
    try:
        filepath = unduh_template()
        return send_file(filepath, as_attachment=True, download_name="template_dimsum_serasa.xlsx")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ekspor-data-aktif", methods=["GET"])
def export_active():
    """Endpoint mengunduh dataset aktif ke .xlsx."""
    try:
        path = export_active_excel()
        if path and os.path.exists(path):
            return send_file(path, as_attachment=True, download_name="active_dataset.xlsx")
        return jsonify({"error": "Data belum ada. Unggah file Excel terlebih dahulu."}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/validasi", methods=["POST"])
def validasi_excel():
    """Endpoint validasi file Excel unggah."""
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    filename = file.filename
    if not filename:
        return jsonify({"error": "No selected file"}), 400

    if filename.lower().endswith(".xlsx"):
        # Simpan ke tmp
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        try:
            panel, warnings = baca_dan_validasi_excel(tmp_path)

            if panel.empty:
                error_message = next(
                    (message for message in warnings if message.startswith("❌")),
                    "Tidak ada baris penjualan valid setelah validasi.",
                )
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": error_message,
                            "warnings": warnings,
                            "data_ready": False,
                        }
                    ),
                    422,
                )

            # Simpan panel ke parquet untuk digunakan oleh training & prediksi
            backup_path = None
            if not panel.empty:
                os.makedirs(os.path.dirname(ACTIVE_DATASET_PATH) or ".", exist_ok=True)
                staged_path = None
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".parquet",
                        dir=os.path.dirname(ACTIVE_DATASET_PATH) or ".",
                        delete=False,
                    ) as staged_file:
                        staged_path = staged_file.name
                    panel.to_parquet(staged_path, index=False)
                    backup_path = backup_active_dataset()
                    os.replace(staged_path, ACTIVE_DATASET_PATH)
                finally:
                    if staged_path and os.path.exists(staged_path):
                        os.unlink(staged_path)

            # Hitung statistik untuk response
            stats = dataset_statistics(panel)

            return jsonify(
                {
                    "success": True,
                    "panel_stats": stats,
                    "warnings": warnings,
                    "data_ready": not panel.empty,
                    "backup_file": os.path.basename(backup_path) if backup_path else None,
                }
            )
        except Exception as e:
            return jsonify({"error": f"Error processing file: {str(e)}"}), 500
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    else:
        return jsonify({"error": "File harus berformat .xlsx"}), 400


@app.route("/input-manual", methods=["GET", "POST"])
def input_manual():
    """Route untuk input rekap harian manual."""
    edit_date = request.args.get("edit", None)

    if request.method == "POST":
        tanggal_str = request.form.get("tanggal", "")
        qty_by_combo = request.form.getlist("qty_by_combo[]")

        if not tanggal_str:
            return jsonify({"error": "Tanggal wajib diisi"}), 400

        # Validasi format tanggal
        try:
            tgl = pd.Timestamp(tanggal_str)
        except:
            return jsonify({"error": "Format tanggal tidak valid, gunakan YYYY-MM-DD"}), 400

        # Cek hari tutup - dimsum umumnya tutup Senin, tapi cek berdasarkan data
        # Cek apakah hari Senin (dayofweek=0)
        if tgl.day_of_week == 0:
            return jsonify({"error": "Hari ini adalah Senin, tutup hari ini. Masukan data hari Rabu ke depan."}), 400
        edit_date = request.form.get("edit_date", "").strip()
        normalized_date = tgl.strftime("%Y-%m-%d")
        if edit_date and edit_date != normalized_date:
            return jsonify({"error": "Tanggal tidak sesuai dengan rekap yang sedang diedit."}), 400
        if os.path.isfile(ACTIVE_DATASET_PATH):
            try:
                active_panel = pd.read_parquet(ACTIVE_DATASET_PATH)
                active_dates = pd.to_datetime(
                    active_panel["Tanggal"], errors="coerce"
                ).dt.normalize()
            except (OSError, ValueError, ImportError, KeyError) as error:
                app.logger.exception("Dataset aktif gagal dibaca sebelum input manual.")
                return jsonify({"error": f"Dataset aktif gagal dibaca: {error}"}), 500
            date_exists = active_dates.eq(tgl.normalize()).any()
            if date_exists and edit_date != normalized_date:
                return jsonify(
                    {"error": "Tanggal sudah memiliki rekap. Buka tautan tanggal tersebut untuk memuat dan menggantinya."}
                ), 409
            if edit_date and not date_exists:
                return jsonify({"error": "Rekap yang akan diedit sudah tidak tersedia."}), 409
        elif edit_date:
            return jsonify({"error": "Rekap yang akan diedit sudah tidak tersedia."}), 409

        if len(qty_by_combo) % 2:
            return jsonify({"error": "Rincian varian dan jumlah porsi tidak lengkap."}), 400

        combos = []
        seen_combinations = set()
        for i in range(0, len(qty_by_combo), 2):
            varian_ukuran = qty_by_combo[i].split("__")
            qty_str = qty_by_combo[i + 1].strip()
            if len(varian_ukuran) != 2 or not qty_str.isdigit():
                return jsonify({"error": "Jumlah porsi harus bilangan bulat nol atau lebih."}), 400

            varian_kode = VARIAN_TO_CODE.get(varian_ukuran[0].strip().lower())
            ukuran_kode = UKURAN_TO_CODE.get(varian_ukuran[1].strip().lower())
            if not varian_kode or not ukuran_kode:
                return jsonify({"error": "Kombinasi varian dan ukuran tidak dikenal."}), 400
            key = (varian_kode, ukuran_kode)
            if key in seen_combinations:
                return jsonify({"error": "Kombinasi varian dan ukuran dikirim lebih dari sekali."}), 400
            seen_combinations.add(key)
            combos.append(
                {
                    "varian": varian_kode,
                    "ukuran": ukuran_kode,
                    "qty": int(qty_str),
                }
            )

        expected_combinations = {
            (variant, size)
            for variant in dict.fromkeys(VARIAN_TO_CODE.values())
            for size in (("Duo", "Trio") if variant == "Mix" else ("M", "L", "XL"))
        }
        if seen_combinations != expected_combinations:
            return jsonify({"error": "Form harus mengirim seluruh 17 kombinasi varian dan ukuran."}), 400

        production_values = {}
        for field in ("prod_total", "prod_sisa"):
            raw_value = request.form.get(field, "").strip()
            if raw_value and not raw_value.isdigit():
                return jsonify({"error": "Total produksi dan sisa harus bilangan bulat nol atau lebih."}), 400
            production_values[field] = int(raw_value) if raw_value else None
        prod_total = production_values["prod_total"]
        prod_sisa = production_values["prod_sisa"]
        if prod_total is None or prod_sisa is None:
            return jsonify(
                {"error": "Total produksi dan sisa wajib diisi untuk setiap tanggal."}
            ), 400

        # Panggil fungsi upsert_manual_day
        from core.preprocessing import upsert_manual_day

        try:
            result = upsert_manual_day(tanggal_str, combos, prod_total, prod_sisa)
            return jsonify({"success": True, "message": result})
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except Exception:
            app.logger.exception("Catatan penjualan manual gagal disimpan.")
            return jsonify({"error": "Gagal menyimpan catatan manual. Periksa log aplikasi."}), 500

    # GET: tampilkan form (dengan dukungan parameter ?edit=YYYY-MM-DD)
    # Ambil 10 tanggal operasional terakhir dari data aktif
    latest_dates = []
    manual_quantities = {}
    manual_prod_total = None
    manual_prod_sisa = None
    manual_edit_error = None
    if os.path.exists(ACTIVE_DATASET_PATH):
        try:
            panel = pd.read_parquet(ACTIVE_DATASET_PATH)
            if edit_date:
                edit_timestamp = pd.Timestamp(edit_date).normalize()
                panel_dates = pd.to_datetime(panel["Tanggal"], errors="coerce").dt.normalize()
                edit_rows = panel.loc[panel_dates == edit_timestamp]
                if edit_rows.empty:
                    manual_edit_error = f"Tidak ada rekap pada {edit_timestamp:%Y-%m-%d} untuk diedit."
                else:
                    for row in edit_rows.itertuples(index=False):
                        key = f"{row.Varian}__{row.Ukuran}"
                        manual_quantities[key] = manual_quantities.get(key, 0) + row.Jumlah
                    for column, target in (("Total", "total"), ("Sisa", "sisa")):
                        if column in edit_rows:
                            values = pd.to_numeric(edit_rows[column], errors="coerce").dropna()
                            if not values.empty:
                                if target == "total":
                                    manual_prod_total = int(values.iloc[0])
                                else:
                                    manual_prod_sisa = int(values.iloc[0])
            if not panel.empty:
                # Ambil 10 terbaru
                latest = (
                    panel.sort_values("Tanggal", ascending=False)["Tanggal"]
                    .drop_duplicates()
                    .head(10)
                )
                latest_dates = [str(d.date()) for d in latest]
        except (OSError, ValueError, ImportError, KeyError) as error:
            app.logger.exception("Dataset aktif gagal dibaca untuk formulir input manual.")
            manual_edit_error = f"Data aktif tidak dapat dibaca untuk mode edit: {error}"

    return render_template(
        "input_manual.html",
        varian_codes=sorted(VARIAN_TO_CODE.values()),
        ukuran_codes=sorted(UKURAN_TO_CODE.values()),
        pcs_per_ukuran=PCS_PER_PORSI,
        latest_dates=latest_dates,
        edit_date=edit_date,
        manual_quantities=manual_quantities,
        manual_prod_total=manual_prod_total,
        manual_prod_sisa=manual_prod_sisa,
        manual_edit_error=manual_edit_error,
    )


@app.route("/input-manual/hapus/<tanggal_str>", methods=["POST"])
def hapus_manual_day(tanggal_str):
    """Route menghapus entri tanggal yang salah input."""
    try:
        result = delete_manual_day(tanggal_str)
        return jsonify({"success": True, "result": result})
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except LookupError as error:
        return jsonify({"success": False, "error": str(error)}), 404
    except FileNotFoundError as error:
        return jsonify({"success": False, "error": str(error)}), 404
    except Exception:
        app.logger.exception("Rekap harian gagal dihapus.")
        return jsonify({"success": False, "error": "Gagal menghapus rekap harian."}), 500


@app.route("/status-latih", methods=["GET"])
def status_latih():
    """Return training progress and validate the installed model artifacts."""
    from core.recommender import load_artifacts

    with TRAINING_LOCK:
        training_state = TRAINING_STATE.copy()
    running = training_state["running"]
    if running:
        return jsonify(
            {
                "sudah_terlatih": False,
                "versi_fitur": FEATURE_VERSION,
                "progress": "sedang...",
                "progress_percent": training_state["progress_percent"],
                "pesan": training_state["message"],
                "error": None,
                "status_artefak": "pelatihan_berlangsung",
            }
        )

    artifacts = load_artifacts()
    is_ready = artifacts.get("status") == "ready"
    if training_state["error"]:
        progress = "gagal"
        message = training_state["message"]
    elif is_ready:
        progress = "selesai"
        metadata = artifacts.get("training_metadata")
        training_date = (
            metadata.get("training_date", "tidak diketahui")
            if isinstance(metadata, dict)
            else "tidak diketahui"
        )
        message = (
            f"Ketiga model aktif dan tervalidasi (fitur v{FEATURE_VERSION}); "
            f"pelatihan terakhir {training_date}."
        )
    else:
        progress = "belum dimulai"
        message = artifacts.get("message", "Model belum siap.")

    return jsonify(
        {
            "sudah_terlatih": is_ready,
            "versi_fitur": artifacts.get("feature_version"),
            "progress": progress,
            "progress_percent": training_state["progress_percent"] if running else (100 if is_ready else 0),
            "pesan": message,
            "error": training_state["error"],
            "status_artefak": artifacts.get("status"),
        }
    )


def _start_model_training():
    if not os.path.exists(ACTIVE_DATASET_PATH):
        return jsonify({"error": "Dataset aktif belum tersedia. Unggah data terlebih dahulu."}), 400

    try:
        panel = pd.read_parquet(ACTIVE_DATASET_PATH)
    except (OSError, ValueError, ImportError) as error:
        app.logger.exception("Dataset aktif gagal dibaca untuk pelatihan.")
        return jsonify({"error": f"Dataset aktif gagal dibaca: {error}"}), 500

    operating_days = int(panel["Tanggal"].nunique()) if "Tanggal" in panel else 0
    feature_days = max(0, operating_days - 14)
    if panel.empty or feature_days < 35:
        return jsonify(
            {
                "error": (
                    "Pelatihan memerlukan minimal 49 hari operasional agar tersedia "
                    f"35 hari sampel setelah pembentukan lag. Data saat ini: {operating_days} hari."
                )
            }
        ), 400

    with TRAINING_LOCK:
        if TRAINING_STATE["running"]:
            return jsonify({"error": "Pelatihan model sedang berlangsung."}), 409
        TRAINING_STATE.update(
            {
                "running": True,
                "progress_percent": 0,
                "message": "Menyiapkan pelatihan model.",
                "error": None,
            }
        )

    training_id = uuid.uuid4().hex
    stage_path = os.path.join(MODELS_DIR, f".staging-{training_id}")
    backup_path = os.path.join(MODELS_DIR, f".backup-{training_id}")

    def update_progress(progress):
        with TRAINING_LOCK:
            TRAINING_STATE["progress_percent"] = progress["progress_percent"]
            TRAINING_STATE["message"] = progress["message"]

    def run_training():
        try:
            from core.model_training import train_models

            os.makedirs(MODELS_DIR, exist_ok=True)
            os.makedirs(backup_path)
            metrics = train_models(
                panel.copy(),
                output_dir=stage_path,
                data_path=ACTIVE_DATASET_PATH,
                progress_callback=update_progress,
            )
            if not all(os.path.isfile(os.path.join(stage_path, name)) for name in TRAINING_ARTIFACTS):
                raise RuntimeError("Pelatihan tidak menghasilkan seluruh artefak wajib.")

            previous_files = []
            for name in TRAINING_ARTIFACTS:
                source = os.path.join(MODELS_DIR, name)
                if os.path.isfile(source):
                    shutil.copy2(source, os.path.join(backup_path, name))
                    previous_files.append(name)

            try:
                for name in TRAINING_ARTIFACTS:
                    os.replace(os.path.join(stage_path, name), os.path.join(MODELS_DIR, name))
            except OSError:
                for name in TRAINING_ARTIFACTS:
                    current_path = os.path.join(MODELS_DIR, name)
                    backup_file = os.path.join(backup_path, name)
                    if name in previous_files:
                        os.replace(backup_file, current_path)
                    elif os.path.exists(current_path):
                        os.unlink(current_path)
                raise

            with TRAINING_LOCK:
                TRAINING_STATE.update(
                    {
                        "running": False,
                        "progress_percent": 100,
                        "message": "Pelatihan selesai; semua model dan evaluasi berhasil disimpan.",
                        "error": None,
                    }
                )
            app.logger.info(
                "Pelatihan selesai. Training ID=%s, WAPE menu=%s.",
                metrics["training_id"],
                metrics["metrics_holdout"]["WAPE"],
            )
        except Exception as error:
            app.logger.exception("Pelatihan model gagal.")
            with TRAINING_LOCK:
                TRAINING_STATE.update(
                    {
                        "running": False,
                        "progress_percent": 0,
                        "message": f"Pelatihan gagal: {error}",
                        "error": str(error),
                    }
                )
        finally:
            for path in (stage_path, backup_path):
                if os.path.isdir(path):
                    try:
                        shutil.rmtree(path)
                    except OSError:
                        app.logger.exception("Gagal membersihkan direktori staging pelatihan %s.", path)

    try:
        threading.Thread(target=run_training, daemon=True, name="dimsum-model-training").start()
    except RuntimeError as error:
        with TRAINING_LOCK:
            TRAINING_STATE.update(
                {
                    "running": False,
                    "message": f"Pelatihan gagal dimulai: {error}",
                    "error": str(error),
                }
            )
        return jsonify({"error": f"Pelatihan gagal dimulai: {error}"}), 500

    return jsonify({"started": True, "message": "Pelatihan dimulai. Progres tersedia di /status-latih."}), 202


@app.route("/latih", methods=["GET"])
def latih():
    return render_template("latih.html", page_title="Latih Model")


@app.route("/latih", methods=["POST"], endpoint="latih_model")
@app.route("/latih-ulang", methods=["POST"], endpoint="latih_ulang")
def start_training():
    return _start_model_training()


@app.route("/prediksi", methods=["GET", "POST"])
def prediksi():
    """Tampilkan halaman prediksi dan hitung penjualan serta kebutuhan produksi."""
    if request.method == "POST":
        if not os.path.exists(ACTIVE_DATASET_PATH):
            return jsonify({"error": "Dataset aktif belum tersedia. Unggah data terlebih dahulu."}), 400

        horizon = request.form.get("horizon", "harian")
        try:
            service_level = int(request.form.get("service_level", "80"))
        except ValueError:
            return jsonify({"error": "Level layanan harus berupa angka."}), 400

        try:
            from core.recommender import forecast_sales_and_production

            panel = pd.read_parquet(ACTIVE_DATASET_PATH)
            result = forecast_sales_and_production(
                panel,
                horizon=horizon,
                service_level=service_level,
                tanggal_start=request.form.get("tanggal_start"),
                tanggal_end=request.form.get("tanggal_end"),
            )
            result["perbandingan_model"] = _prediction_model_comparison()
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except Exception:
            app.logger.exception("Prediksi penjualan dan produksi gagal.")
            return jsonify({"error": "Prediksi gagal diproses. Periksa log aplikasi."}), 500

        return jsonify({"success": True, "hasil": result})
    historical_profile = None
    historical_profile_error = None
    if os.path.isfile(ACTIVE_DATASET_PATH):
        try:
            from core.recommender import analyze_historical_patterns

            historical_profile = analyze_historical_patterns(
                pd.read_parquet(ACTIVE_DATASET_PATH)
            )
        except (OSError, ValueError, ImportError) as error:
            app.logger.exception("Analisis pola historis untuk halaman prediksi gagal.")
            historical_profile_error = str(error)
    else:
        historical_profile_error = "Dataset aktif belum tersedia."
    return render_template(
        "prediksi.html",
        page_title="Prediksi AI",
        historical_profile=historical_profile,
        historical_profile_error=historical_profile_error,
    )


def _prediction_model_comparison():
    evaluation_path = os.path.join(MODELS_DIR, "eval_metrics.json")
    if not os.path.isfile(evaluation_path):
        return {
            "tersedia": False,
            "pesan": "Belum ada evaluasi model. Jalankan pelatihan untuk menampilkan perbandingan.",
        }

    try:
        with open(evaluation_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        app.logger.exception("Hasil evaluasi model gagal dibaca untuk halaman prediksi.")
        return {
            "tersedia": False,
            "pesan": f"Hasil evaluasi model tidak dapat dibaca: {error}",
        }

    comparison = metrics.get("model_comparison")
    if not isinstance(comparison, dict) or not comparison:
        return {
            "tersedia": False,
            "pesan": "Evaluasi tersedia, tetapi belum berisi perbandingan setiap model.",
        }
    return {
        "tersedia": True,
        "generated_at": metrics.get("generated_at"),
        "holdout_size": metrics.get("holdout_size"),
        "model_comparison": comparison,
    }


@app.route("/ringkasan", methods=["GET", "POST"])
def ringkasan():
    """Render or return calculated sales summaries from the active dataset."""
    if not os.path.exists(ACTIVE_DATASET_PATH):
        if request.method == "POST":
            return jsonify({"error": "Dataset aktif belum tersedia."}), 404
        return render_template(
            "ringkasan.html",
            page_title="Ringkasan",
            summary=None,
            summary_error="Belum ada dataset aktif untuk diringkas.",
        )

    try:
        panel = pd.read_parquet(ACTIVE_DATASET_PATH)
        summary = _build_sales_summary(panel)
    except (OSError, ValueError, ImportError) as error:
        app.logger.exception("Ringkasan dataset aktif gagal dihitung.")
        if request.method == "POST":
            return jsonify({"error": f"Ringkasan gagal dihitung: {error}"}), 500
        return render_template(
            "ringkasan.html",
            page_title="Ringkasan",
            summary=None,
            summary_error=f"Ringkasan gagal dihitung: {error}",
        )

    if request.method == "POST":
        return jsonify({"success": True, "summary": summary})
    return render_template("ringkasan.html", page_title="Ringkasan", summary=summary)


def _build_sales_summary(panel):
    required = {"Tanggal", "Varian", "Ukuran", "Jumlah"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Kolom dataset tidak lengkap: {', '.join(sorted(missing))}.")
    if panel.empty:
        raise ValueError("Dataset aktif kosong.")

    data = panel.copy()
    data["Tanggal"] = pd.to_datetime(data["Tanggal"], errors="coerce")
    data["Jumlah"] = pd.to_numeric(data["Jumlah"], errors="coerce")
    if "Jumlah_Butir" in data.columns:
        data["Jumlah_Butir"] = pd.to_numeric(data["Jumlah_Butir"], errors="coerce")
    else:
        data["Jumlah_Butir"] = data["Jumlah"] * data["Ukuran"].map(PCS_PER_PORSI)
    if (
        data["Tanggal"].isna().any()
        or data["Jumlah"].isna().any()
        or data["Jumlah_Butir"].isna().any()
        or (data["Jumlah"] < 0).any()
        or (data["Jumlah_Butir"] < 0).any()
    ):
        raise ValueError("Tanggal, porsi, atau butir pada dataset tidak valid.")

    totals = data.groupby("Varian")[["Jumlah", "Jumlah_Butir"]].sum()
    total_portions = int(totals["Jumlah"].sum())
    total_pieces = int(totals["Jumlah_Butir"].sum())
    variant_rows = []
    for variant in dict.fromkeys(VARIAN_TO_CODE.values()):
        portions = int(totals.loc[variant, "Jumlah"]) if variant in totals.index else 0
        pieces = int(totals.loc[variant, "Jumlah_Butir"]) if variant in totals.index else 0
        variant_rows.append(
            {
                "varian": variant,
                "porsi": portions,
                "butir": pieces,
                "kontribusi_persen": round(pieces / total_pieces * 100, 2) if total_pieces else 0,
            }
        )
    ranked = sorted(variant_rows, key=lambda row: row["butir"], reverse=True)

    return {
        "total_porsi": total_portions,
        "total_butir": total_pieces,
        "hari_operasional": int(data["Tanggal"].dt.normalize().nunique()),
        "rentang_tanggal": f"{data['Tanggal'].min():%Y-%m-%d} – {data['Tanggal'].max():%Y-%m-%d}",
        "varian_terlaris": ranked[0]["varian"] if ranked and total_pieces else "—",
        "varian_terendah": ranked[-1]["varian"] if ranked and total_pieces else "—",
        "varian": variant_rows,
    }


@app.route("/reset", methods=["GET", "POST"])
def reset():
    """Show the reset preview; model artifacts are always protected."""
    from core.recommender import reset_data

    if request.method == "POST":
        result = reset_data()
        return jsonify({"success": True, "result": result})
    return render_template(
        "reset.html",
        page_title="Reset Data",
        reset_preview=reset_data(),
    )


@app.route("/evaluasi", methods=["GET", "POST"])
def evaluasi():
    """Return the most recent validated training evaluation."""
    if request.method == "POST":
        eval_path = os.path.join(MODELS_DIR, "eval_metrics.json")
        if not os.path.exists(eval_path):
            return jsonify({"error": "Belum ada hasil evaluasi. Latih model terlebih dahulu."}), 404
        try:
            with open(eval_path, "r", encoding="utf-8") as file:
                metrics = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            app.logger.exception("Artefak evaluasi gagal dibaca.")
            return jsonify({"error": f"Hasil evaluasi tidak dapat dibaca: {error}"}), 500
        return jsonify({"success": True, "metrics": metrics})
    return render_template("evaluasi.html", page_title="Evaluasi Model")


if __name__ == "__main__":
    if APP_ENV == "production":
        raise RuntimeError("Jalankan mode produksi melalui server WSGI di belakang HTTPS.")
    debug_enabled = (
        os.environ.get("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
    )
    app.run(debug=debug_enabled, host="127.0.0.1", port=5000)