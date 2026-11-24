"""
Konfigurasi Domain dan Fitur untuk Sistem Prediksi Dimsum Serasa.
Bersifat mutlak non-finansial: hanya satuan porsi, butir, adonan, dan level layanan.
Semua fitur mustai pakai encoding tetap dari config ini (bukan .cat.codes dinamis).
"""

import os

# === 6 Varian Resmi & Pemetaan Kode Tetap ===
# Alias kode varian: ori/original -> Original, nori -> Mentai Nori, keju -> Mentai Cheese, bbq/spicy bbq -> Spicy BBQ, mix -> Mix, goreng/dimsum goreng -> Dimsum Goreng
VARIAN_TO_CODE = {
    "original": "Original",
    "ori": "Original",
    "mentai nori": "Mentai Nori",
    "nori": "Mentai Nori",
    "mentai cheese": "Mentai Cheese",
    "keju": "Mentai Cheese",
    "spicy bbq": "Spicy BBQ",
    "bbq": "Spicy BBQ",
    "mix": "Mix",
    "dimsum goreng": "Dimsum Goreng",
    "goreng": "Dimsum Goreng",
}

# === 5 Ukuran Resmi & Konversi Porsi ke Butir ===
# 17 kombinasi valid: Mix hanya Duo/Trio, 5 varian lain M/L/XL/Duo/Trio
# Semua kunci diaktifkan case-insensitive (M/m, L/l, XL/xl, Duo/duo, Trio/trio)
UKURAN_TO_CODE = {
    "M": "M",
    "m": "M",
    "L": "L",
    "l": "L",
    "XL": "XL",
    "xl": "XL",
    "Duo": "Duo",
    "duo": "Duo",
    "Trio": "Trio",
    "trio": "Trio",
}

PCS_PER_PORSI = {
    "M": 4,
    "L": 6,
    "XL": 8,
    "Duo": 6,
    "Trio": 8,
}

# === Batasan Mutlak (Wajib Dipatuhi di Semua Tahap) ===
# Fokus 100% pada perencanaan produksi dalam satuan porsi, butir, adonan dasar, dan level layanan (%).
# Dilarang menambahkan fitur atau istilah finansial (harga, modal, biaya, profit, laba, rupiah).
# Hari stok habis (Sisa <= 0) diperlakukan sebagai batas bawah permintaan (censored demand),
# dan rekomendasi produksi bersifat bahan pertimbangan (bukan keputusan otomatis).

# === Kalender 2026 ===
# Libur nasional & cuti bersama 2026
HOLIDAYS_2026 = [
    "2026-01-01",  # Natal
    "2026-02-05",  # Imlek
    "2026-03-29",  # Penanggalan
    "2026-04-01",  # Cuti bersama hari ke-1
    "2026-04-02",  # Cuti bersama hari ke-2
    "2026-04-03",  # Cuti bersama hari ke-3 & rilis Dimsum Goreng
    "2026-05-01",  # Hari Buruh
    "2026-05-15",  # Waisak
    "2026-06-01",  # Hari jadi Indonesia
    "2026-08-17",  # Hari kemerdekaan
    "2026-12-25",  # Natal ke-2
]

# Libur Sekolah 2026 (31 hari Januari + 30 hari Juni)
LIBUR_SEKOLAH_2026 = [
    "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05",
    "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10",
    "2026-01-11", "2026-01-12", "2026-01-13", "2026-01-14", "2026-01-15",
    "2026-01-16", "2026-01-17", "2026-01-18", "2026-01-19", "2026-01-20",
    "2026-01-21", "2026-01-22", "2026-01-23", "2026-01-24", "2026-01-25",
    "2026-01-26", "2026-01-27", "2026-01-28", "2026-01-29", "2026-01-30",
    "2026-01-31",
    "2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05",
    "2026-06-06", "2026-06-07", "2026-06-08", "2026-06-09", "2026-06-10",
    "2026-06-11", "2026-06-12", "2026-06-13", "2026-06-14", "2026-06-15",
    "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-19", "2026-06-20",
    "2026-06-21", "2026-06-22", "2026-06-23", "2026-06-24", "2026-06-25",
    "2026-06-26", "2026-06-27", "2026-06-28", "2026-06-29", "2026-06-30",
]

# Event Dates 2026 (8 event terpenting)
EVENT_DATES_2026 = [
    "2026-03-29",  # Penanggalan
    "2026-04-01",  # Cuti bersama ke-1
    "2026-04-02",  # Cuti bersama ke-2
    "2026-04-03",  # Cuti bersama ke-3 & rilis Dimsum Goreng
    "2026-05-01",  # Hari Buruh
    "2026-05-15",  # Waisak
    "2026-06-01",  # Hari jadi Indonesia
    "2026-08-17",  # Hari kemerdekaan
]

# === Fitur Kuantil & Level Layanan ===
SERVICE_LEVELS = [50, 60, 70, 80, 90, 95]
DIMSUM_GORENG_RELEASE = "2026-04-03"  # Level layanan untuk kuantil prediksi

# === Identifikasi Fitur (Wajib Ada di Setiap File Fitur) ===
# FEATURE_VERSION: Digunakan untuk mendeteksi model stale di recommender.py
# Pastikan setiap file fitur menyertakan variabel ini dengan value yang konsisten
FEATURE_VERSION = 3

# === Path Standar Berkas ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data")
ACTIVE_DATASET_PATH = os.path.join(DATA_PATH, "active_dataset.parquet")
MAX_UPLOAD_SIZE_BYTES = 16 * 1024 * 1024
FORECAST_HISTORY_PATH = os.path.join(DATA_PATH, "forecast_history.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RF_MENU_UKURAN_PATH = os.path.join(MODELS_DIR, "rf_menu_ukuran.joblib")
RF_VARIAN_PATH = os.path.join(MODELS_DIR, "rf_varian.joblib")
RF_ADONAN_PATH = os.path.join(MODELS_DIR, "rf_adonan.joblib")
QUANTILES_PATH = os.path.join(MODELS_DIR, "quantiles.json")
EVAL_METRICS_PATH = os.path.join(MODELS_DIR, "eval_metrics.json")
TRAINING_METADATA_PATH = os.path.join(MODELS_DIR, "training_metadata.json")