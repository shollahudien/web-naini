"""Konstanta bisnis, validasi, kalender, dan lokasi artefak Dimsum Serasa."""

from __future__ import annotations

from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
ACTIVE_DATASET_PATH = DATA_DIR / "active_dataset.parquet"
FORECAST_HISTORY_PATH = DATA_DIR / "forecast_history.json"
EXAMPLE_DATASET_PATH = DATA_DIR / "contoh_penjualan.xlsx"

VARIANTS = (
    "Original",
    "Mentai Nori",
    "Mentai Cheese",
    "Spicy BBQ",
    "Mix",
    "Dimsum Goreng",
)

SIZES = ("M", "L", "XL", "Duo", "Trio")
VALID_SIZES_TEXT = ", ".join(SIZES)

ACTIVE_COMBINATIONS = (
    ("Original", "M"),
    ("Original", "L"),
    ("Original", "XL"),
    ("Mentai Nori", "M"),
    ("Mentai Nori", "L"),
    ("Mentai Nori", "XL"),
    ("Mentai Cheese", "M"),
    ("Mentai Cheese", "L"),
    ("Mentai Cheese", "XL"),
    ("Spicy BBQ", "M"),
    ("Spicy BBQ", "L"),
    ("Spicy BBQ", "XL"),
    ("Mix", "Duo"),
    ("Mix", "Trio"),
    ("Dimsum Goreng", "M"),
    ("Dimsum Goreng", "L"),
    ("Dimsum Goreng", "XL"),
)

PCS_PER_PORSI = {
    "M": 4,
    "L": 6,
    "XL": 8,
    "Duo": 6,
    "Trio": 8,
}

VARIAN_TO_CODE = {
    "Original": 1,
    "Mentai Nori": 2,
    "Mentai Cheese": 3,
    "Spicy BBQ": 4,
    "Mix": 5,
    "Dimsum Goreng": 6,
}
UKURAN_TO_CODE = {"M": 1, "L": 2, "XL": 3, "Duo": 4, "Trio": 5}

VARIANT_CODES = VARIAN_TO_CODE
SIZE_CODES = UKURAN_TO_CODE
FEATURE_VERSION = 2

FEATURE_LABELS = {
    "varian_code": "Kode varian",
    "ukuran_code": "Kode ukuran",
    "pcs_per_porsi": "Jumlah butir per porsi",
    "day_of_week": "Hari dalam minggu",
    "is_weekend": "Hari akhir pekan",
    "day_of_month": "Tanggal dalam bulan",
    "gap_hari_tutup": "Jarak sejak hari tutup sebelumnya",
    "is_after_closed": "Kondisi setelah hari tutup",
    "is_holiday": "Hari libur",
    "is_pre_holiday": "Hari menjelang libur",
    "is_post_holiday": "Hari setelah libur",
    "habis_kemarin": "Status stok habis hari sebelumnya",
    "lag_1": "Penjualan butir hari sebelumnya",
    "lag_2": "Penjualan butir 2 hari lalu",
    "lag_3": "Penjualan butir 3 hari lalu",
    "lag_7": "Penjualan butir 7 hari lalu",
    "lag_14": "Penjualan butir 14 hari lalu",
    "roll_mean_3": "Rata-rata penjualan 3 hari terakhir",
    "roll_mean_7": "Rata-rata penjualan 7 hari terakhir",
    "roll_mean_14": "Rata-rata penjualan 14 hari terakhir",
    "roll_mean_28": "Rata-rata penjualan 28 hari terakhir",
    "roll_std_7": "Naik-turunnya penjualan 7 hari terakhir",
    "roll_max_7": "Penjualan tertinggi 7 hari terakhir",
    "dow_mean_4": "Rata-rata 4 hari sejenis terakhir",
    "prev_is_zero": "Status tanpa penjualan hari sebelumnya",
    "zero_count_7": "Jumlah hari tanpa penjualan 7 hari terakhir",
    "hit_rate_7": "Frekuensi hari terjual 7 hari terakhir",
    "hit_rate_14": "Frekuensi hari terjual 14 hari terakhir",
    "nonzero_mean_14": "Rata-rata butir saat terjual 14 hari terakhir",
    "zero_streak": "Rentetan hari tanpa penjualan",
}


def normalize_key(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().casefold().split())


def normalize_column_name(value: object) -> str:
    """Bersihkan nama kolom Excel: hapus spasi tepi, lowercase, rapikan spasi."""
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


BASE_DOUGH_VARIANT = "Original"
GORENG_VARIANT = "Dimsum Goreng"
GORENG_RELEASE_DATE = date(2026, 4, 3)

SALES_REQUIRED_COLUMNS = ("Tanggal", "Varian", "Ukuran", "Jumlah")
PRODUCTION_REQUIRED_COLUMNS = ("Tanggal", "Total", "Sisa")

COL_DATE = "Tanggal"
COL_VARIAN = "Varian"
COL_UKURAN = "Ukuran"
COL_JUMLAH = "Jumlah"
COL_BUTIR = "butir"
COL_STOK_HABIS = "stok_habis"
COL_PRODUKSI_TOTAL = "produksi_total"
COL_SISA_TOTAL = "sisa_total"
SOURCE_ROWS_COLUMN = "__source_rows__"
PRODUCTION_COLUMNS_INTERNAL = (COL_DATE, COL_PRODUKSI_TOTAL, COL_SISA_TOTAL)

COLUMN_ALIASES = {
    normalize_column_name("Tanggal"): COL_DATE,
    normalize_column_name("Tgl"): COL_DATE,
    normalize_column_name("Date"): COL_DATE,
    normalize_column_name("Tanggal Transaksi"): COL_DATE,
    normalize_column_name("Tanggal Penjualan"): COL_DATE,
    normalize_column_name("Varian"): COL_VARIAN,
    normalize_column_name("Menu"): COL_VARIAN,
    normalize_column_name("Produk"): COL_VARIAN,
    normalize_column_name("Rasa"): COL_VARIAN,
    normalize_column_name("Jenis"): COL_VARIAN,
    normalize_column_name("Nama Varian"): COL_VARIAN,
    normalize_column_name("Ukuran"): COL_UKURAN,
    normalize_column_name("Size"): COL_UKURAN,
    normalize_column_name("Porsi"): COL_UKURAN,
    normalize_column_name("Ukuran Porsi"): COL_UKURAN,
    normalize_column_name("Jumlah"): COL_JUMLAH,
    normalize_column_name("Terjual"): COL_JUMLAH,
    normalize_column_name("Jumlah Terjual"): COL_JUMLAH,
    normalize_column_name("Jumlah Porsi"): COL_JUMLAH,
    normalize_column_name("Qty"): COL_JUMLAH,
    normalize_column_name("Total"): COL_PRODUKSI_TOTAL,
    normalize_column_name("Total Butir"): COL_PRODUKSI_TOTAL,
    normalize_column_name("Sisa"): COL_SISA_TOTAL,
    normalize_column_name("Sisa Butir"): COL_SISA_TOTAL,
}

VARIANT_CODE_ALIASES = {
    "ori": "Original",
    "original": "Original",
    "nori": "Mentai Nori",
    "mentai nori": "Mentai Nori",
    "keju": "Mentai Cheese",
    "mentai cheese": "Mentai Cheese",
    "bbq": "Spicy BBQ",
    "spicy bbq": "Spicy BBQ",
    "mix": "Mix",
    "goreng": "Dimsum Goreng",
    "dimsum goreng": "Dimsum Goreng",
}

SIZE_CODE_ALIASES = {
    "m": "M",
    "l": "L",
    "xl": "XL",
    "duo": "Duo",
    "trio": "Trio",
}

VARIANT_ALIASES = {normalize_key(name): name for name in VARIANTS}
VARIANT_ALIASES.update(VARIANT_CODE_ALIASES)
SIZE_ALIASES = {normalize_key(name): name for name in SIZES}
SIZE_ALIASES.update({"x l": "XL", "xl": "XL", **SIZE_CODE_ALIASES})

SALES_SHEET_NAME = normalize_column_name("Penjualan")
PRODUCTION_SHEET_NAME = normalize_column_name("Produksi")
IGNORED_SHEET_NAMES = frozenset(
    {
        normalize_column_name("Petunjuk"),
        normalize_column_name("Cara Pakai"),
        normalize_column_name("Catatan Koreksi"),
    }
)

HOLIDAYS_2026 = {
    date(2026, 1, 1): "Tahun Baru 2026 Masehi",
    date(2026, 1, 16): "Isra Mikraj Nabi Muhammad SAW",
    date(2026, 2, 17): "Tahun Baru Imlek 2577 Kongzili",
    date(2026, 3, 19): "Hari Suci Nyepi (Tahun Baru Saka 1948)",
    date(2026, 3, 21): "Idulfitri 1447 H",
    date(2026, 3, 22): "Idulfitri 1447 H",
    date(2026, 4, 3): "Wafat Yesus Kristus",
    date(2026, 4, 5): "Kebangkitan Yesus Kristus (Paskah)",
    date(2026, 5, 1): "Hari Buruh Internasional",
    date(2026, 5, 14): "Kenaikan Yesus Kristus",
    date(2026, 5, 27): "Iduladha 1447 H",
    date(2026, 5, 31): "Hari Raya Waisak 2570 BE",
    date(2026, 6, 1): "Hari Lahir Pancasila",
    date(2026, 6, 16): "1 Muharam Tahun Baru Islam 1448 H",
    date(2026, 8, 17): "Proklamasi Kemerdekaan RI",
    date(2026, 8, 25): "Maulid Nabi Muhammad SAW",
    date(2026, 12, 25): "Kelahiran Yesus Kristus",
}

CUTI_BERSAMA_2026 = {
    date(2026, 2, 16): "Cuti Bersama Imlek 2577",
    date(2026, 3, 18): "Cuti Bersama Hari Suci Nyepi",
    date(2026, 3, 20): "Cuti Bersama Idulfitri 1447 H",
    date(2026, 3, 23): "Cuti Bersama Idulfitri 1447 H",
    date(2026, 3, 24): "Cuti Bersama Idulfitri 1447 H",
    date(2026, 5, 15): "Cuti Bersama Kenaikan Yesus Kristus",
    date(2026, 5, 28): "Cuti Bersama Iduladha 1447 H",
    date(2026, 12, 24): "Cuti Bersama Kelahiran Yesus Kristus",
}

HOLIDAY_DATES = frozenset(HOLIDAYS_2026) | frozenset(CUTI_BERSAMA_2026)

SERVICE_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
DEFAULT_SERVICE_LEVEL = 0.8
FORECAST_PERIODS = {
    "harian": {"label": "Harian", "hari": 1},
    "mingguan": {"label": "Mingguan", "hari": 7},
    "bulanan": {"label": "Bulanan", "hari": 30},
}
PROPORTION_WINDOW = 28
MAX_ZERO_STREAK = 14
UNKNOWN_VALUE = -1

MODEL_FILES = {
    "menu_ukuran": "rf_menu_ukuran.joblib",
    "varian": "rf_varian.joblib",
    "adonan": "rf_adonan.joblib",
}
QUANTILES_FILE = "quantiles.json"
EVAL_METRICS_FILE = "eval_metrics.json"


def service_key(level: float) -> str:
    return f"{float(level):g}"
