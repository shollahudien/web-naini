"""Validasi Excel, panel harian operasional, dan pengelolaan dataset aktif."""

from __future__ import annotations

import io
import pickle
from datetime import date, timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .config import (
    ACTIVE_DATASET_PATH,
    COLUMN_ALIASES,
    COL_BUTIR,
    COL_DATE,
    COL_JUMLAH,
    COL_PRODUKSI_TOTAL,
    COL_SISA_TOTAL,
    COL_STOK_HABIS,
    COL_UKURAN,
    COL_VARIAN,
    DATA_DIR,
    EXAMPLE_DATASET_PATH,
    GORENG_RELEASE_DATE,
    GORENG_VARIANT,
    IGNORED_SHEET_NAMES,
    PCS_PER_PORSI,
    PRODUCTION_COLUMNS_INTERNAL,
    PRODUCTION_REQUIRED_COLUMNS,
    PRODUCTION_SHEET_NAME,
    SALES_REQUIRED_COLUMNS,
    SALES_SHEET_NAME,
    SIZE_ALIASES,
    SOURCE_ROWS_COLUMN,
    UKURAN_TO_CODE,
    VALID_SIZES_TEXT,
    VARIANT_ALIASES,
    VARIAN_TO_CODE,
    normalize_column_name,
)

CANONICAL_COLUMNS = COLUMN_ALIASES
INSTRUCTION_SHEETS = IGNORED_SHEET_NAMES


class ValidationError(ValueError):
    """Kesalahan validasi berkas yang ditampilkan langsung ke pengguna."""


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [normalize_column_name(column) for column in result.columns]
    return result.rename(columns=CANONICAL_COLUMNS)


def _normalize_values(series: pd.Series, aliases: dict[str, str]) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()

    def translate(value: object) -> object:
        if pd.isna(value):
            return None
        return aliases.get(" ".join(str(value).split()))

    return text.map(translate)


def _has_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> bool:
    required_canonical = {
        CANONICAL_COLUMNS.get(normalize_column_name(column), column) for column in required
    }
    return required_canonical.issubset(_normalize_columns(frame).columns)


def _parse_dates(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    ambiguous = text.str.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{4}").fillna(False)
    if ambiguous.any():
        parsed.loc[ambiguous] = pd.to_datetime(
            text[ambiguous], errors="coerce", format="mixed", dayfirst=True
        )
    numeric = pd.to_numeric(text, errors="coerce")
    serial_like = text.str.fullmatch(r"\d+(?:\.\d+)?").fillna(False)
    if serial_like.any():
        parsed.loc[serial_like] = pd.to_datetime(
            numeric[serial_like], unit="D", origin="1899-12-30", errors="coerce"
        )
    parsed = parsed.dt.normalize()
    return parsed.mask(~parsed.dt.year.between(2000, 2100))


def _parse_numbers(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _excel_row(index: object) -> int:
    return int(index) + 2 if isinstance(index, (int, np.integer)) else -1


def _limit_issues(issues: list[str]) -> str:
    shown = issues[:8]
    message = "; ".join(shown)
    if len(issues) > len(shown):
        message += f"; dan {len(issues) - len(shown)} baris lainnya"
    return message


def parse_sales_sheet(raw_sheet: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Bersihkan Sheet Penjualan dan agregasi duplikat (Tanggal, Varian, Ukuran)."""
    if raw_sheet.empty:
        raise ValidationError("Sheet penjualan kosong. Isi minimal satu baris transaksi.")

    frame = _normalize_columns(raw_sheet.copy())
    missing = [column for column in SALES_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValidationError(
            "Kolom wajib tidak lengkap pada Sheet Penjualan: "
            + ", ".join(missing)
            + ". Kolom yang diterima: "
            + ", ".join(SALES_REQUIRED_COLUMNS)
            + "."
        )

    dates = _parse_dates(frame[COL_DATE])
    amounts = _parse_numbers(frame[COL_JUMLAH])
    variants = _normalize_values(frame[COL_VARIAN], VARIANT_ALIASES)
    sizes = _normalize_values(frame[COL_UKURAN], SIZE_ALIASES)

    issues: list[str] = []
    for index in frame.index:
        row_number = _excel_row(index)
        prefix = f"baris {row_number}" if row_number > 0 else f"indeks {index}"
        date_value = frame[COL_DATE].loc[index]
        amount_value = frame[COL_JUMLAH].loc[index]
        variant_value = frame[COL_VARIAN].loc[index]
        size_value = frame[COL_UKURAN].loc[index]
        if pd.isna(dates.loc[index]):
            issues.append(f"{prefix}: Tanggal kosong atau tidak valid (nilai: {date_value!r})")
        if pd.isna(amounts.loc[index]):
            issues.append(f"{prefix}: Jumlah kosong atau bukan angka (nilai: {amount_value!r})")
        elif amounts.loc[index] < 0:
            issues.append(f"{prefix}: Jumlah negatif (nilai: {amount_value!r})")
        if pd.isna(variants.loc[index]):
            issues.append(f"{prefix}: Varian tidak dikenali (nilai: {variant_value!r})")
        if pd.isna(sizes.loc[index]):
            issues.append(
                f"{prefix}: Ukuran {size_value!r} tidak valid. Gunakan: {VALID_SIZES_TEXT}"
            )

    if issues:
        raise ValidationError("Data penjualan ditolak: " + _limit_issues(issues) + ".")

    before_release = (variants == GORENG_VARIANT) & (dates < pd.Timestamp(GORENG_RELEASE_DATE))
    if before_release.any():
        keep = ~before_release
        dates = dates.loc[keep]
        amounts = amounts.loc[keep]
        variants = variants.loc[keep]
        sizes = sizes.loc[keep]

    clean = pd.DataFrame(
        {
            COL_DATE: dates.dt.date,
            COL_VARIAN: variants,
            COL_UKURAN: sizes,
            COL_JUMLAH: amounts.astype(float),
        }
    )
    aggregated = (
        clean.groupby([COL_DATE, COL_VARIAN, COL_UKURAN], as_index=False, sort=False)[
            COL_JUMLAH
        ]
        .sum()
        .reset_index(drop=True)
    )
    if aggregated.empty:
        raise ValidationError("Tidak ada baris penjualan yang dapat diproses.")
    return aggregated, len(frame)


def _empty_production_columns(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()
    panel[COL_STOK_HABIS] = np.nan
    panel[COL_PRODUKSI_TOTAL] = np.nan
    panel[COL_SISA_TOTAL] = np.nan
    return panel


def build_sales_panel(aggregated: pd.DataFrame, source_rows: int) -> pd.DataFrame:
    """Bentuk panel harian: hari tutup dibuang, kombinasi tersedia diisi nol."""
    dates = sorted(aggregated[COL_DATE].unique())
    available = aggregated[[COL_VARIAN, COL_UKURAN]].drop_duplicates()
    frames: list[pd.DataFrame] = []
    for current_date in dates:
        combinations = available
        if current_date < GORENG_RELEASE_DATE:
            combinations = combinations[combinations[COL_VARIAN] != GORENG_VARIANT]
        combinations = combinations.copy().reset_index(drop=True)
        combinations[COL_DATE] = current_date
        frames.append(combinations)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.merge(
        aggregated, on=[COL_DATE, COL_VARIAN, COL_UKURAN], how="left", validate="one_to_one"
    )
    panel[COL_JUMLAH] = panel[COL_JUMLAH].fillna(0.0).astype(float)
    panel[COL_BUTIR] = panel[COL_JUMLAH] * panel[COL_UKURAN].map(PCS_PER_PORSI)
    panel[SOURCE_ROWS_COLUMN] = int(source_rows)

    panel["_variants_order"] = panel[COL_VARIAN].map(VARIAN_TO_CODE)
    panel["_sizes_order"] = panel[COL_UKURAN].map(UKURAN_TO_CODE)
    panel = panel.sort_values([COL_DATE, "_variants_order", "_sizes_order"]).drop(
        columns=["_variants_order", "_sizes_order"]
    )
    return _empty_production_columns(panel.reset_index(drop=True))


def attach_production(
    panel: pd.DataFrame, raw_sheet: pd.DataFrame | None
) -> tuple[pd.DataFrame, list[str]]:
    """Tambahkan catatan produksi opsional; selisih hanya menjadi peringatan."""
    panel = _empty_production_columns(panel)
    if raw_sheet is None or raw_sheet.empty:
        return panel, []

    warnings: list[str] = []
    frame = _normalize_columns(raw_sheet.copy())
    missing = [column for column in PRODUCTION_COLUMNS_INTERNAL if column not in frame.columns]
    if missing:
        labels = {
            COL_DATE: "Tanggal",
            COL_PRODUKSI_TOTAL: "Total",
            COL_SISA_TOTAL: "Sisa",
        }
        return panel, [
            "Sheet produksi tidak diproses karena kolom wajib tidak lengkap: "
            + ", ".join(labels[column] for column in missing)
            + "."
        ]

    dates = _parse_dates(frame[COL_DATE])
    totals = _parse_numbers(frame[COL_PRODUKSI_TOTAL])
    leftovers = _parse_numbers(frame[COL_SISA_TOTAL])
    invalid = dates.isna() | totals.isna() | (totals < 0)
    if invalid.any():
        warnings.append(
            f"{int(invalid.sum())} baris produksi diabaikan karena Tanggal/Total tidak valid."
        )

    valid = pd.DataFrame(
        {
            COL_DATE: dates.loc[~invalid].dt.date,
            COL_PRODUKSI_TOTAL: totals.loc[~invalid].astype(float),
            COL_SISA_TOTAL: leftovers.loc[~invalid].astype(float),
        }
    )
    if valid.empty:
        warnings.append("Tidak ada baris produksi yang dapat diproses.")
        return panel, warnings

    daily = (
        valid.groupby(COL_DATE, as_index=False)
        .agg(
            produksi_total=(COL_PRODUKSI_TOTAL, "sum"),
            sisa_total=(
                COL_SISA_TOTAL,
                lambda values: np.nan if values.isna().any() else values.sum(),
            ),
        )
        .reset_index(drop=True)
    )
    actual_by_date = panel.groupby(COL_DATE)[COL_BUTIR].sum()

    by_date = daily.set_index(COL_DATE)
    mismatch_dates: list[str] = []
    for current_date, row in by_date.iterrows():
        if current_date not in actual_by_date.index:
            warnings.append(
                f"Tanggal produksi {current_date.strftime('%d-%m-%Y')} tidak ditemukan pada penjualan."
            )
            continue
        sisa = row["sisa_total"]
        if pd.notna(sisa):
            penjualan = float(actual_by_date.loc[current_date])
            total_sisa = float(row["produksi_total"] - sisa)
            difference = total_sisa - penjualan
            if abs(difference) > 1e-6:
                mismatch_dates.append(
                    f"{current_date.isoformat()} ({current_date.strftime('%d-%m-%Y')}): "
                    f"Total-Sisa {row['produksi_total']:,.0f} - {sisa:,.0f} = "
                    f"{total_sisa:,.0f} butir vs penjualan {penjualan:,.0f} butir, "
                    f"selisih {difference:+,.0f} butir"
                )
    if mismatch_dates:
        warnings.append(
            "Peringatan: selisih antara Total-Sisa dan penjualan pada "
            + ", ".join(mismatch_dates)
            + ". Data tetap disimpan."
        )

    panel[COL_PRODUKSI_TOTAL] = panel[COL_DATE].map(by_date["produksi_total"])
    panel[COL_SISA_TOTAL] = panel[COL_DATE].map(by_date["sisa_total"])
    stock_map = {}
    for current_date, row in by_date.iterrows():
        sisa = row["sisa_total"]
        stock_map[current_date] = np.nan if pd.isna(sisa) else (1.0 if sisa <= 0 else 0.0)
    panel[COL_STOK_HABIS] = panel[COL_DATE].map(stock_map)
    return panel, warnings


def validate_workbook_detailed(
    file_stream: BinaryIO, filename: str
) -> tuple[pd.DataFrame, dict]:
    name = Path(filename).name
    if not name.lower().endswith(".xlsx"):
        raise ValidationError("Hanya berkas berekstensi .xlsx yang diterima.")

    if hasattr(file_stream, "seek") and hasattr(file_stream, "tell"):
        position = file_stream.tell()
        file_stream.seek(0, 2)
        is_empty = file_stream.tell() == 0
        file_stream.seek(position)
        if is_empty:
            raise ValidationError(
                "Berkas Excel kosong. Pilih berkas yang berisi data penjualan."
            )

    try:
        workbook = pd.ExcelFile(file_stream)
    except Exception as exc:
        raise ValidationError(
            "Berkas tidak dapat dibaca sebagai .xlsx. Periksa kembali format berkas."
        ) from exc
    if not workbook.sheet_names:
        raise ValidationError("Berkas Excel tidak memiliki sheet.")

    sheet_names = list(workbook.sheet_names)
    sheet_keys = {name: normalize_column_name(name) for name in sheet_names}
    sales_sheet = next(
        (name for name in sheet_names if sheet_keys[name] == SALES_SHEET_NAME),
        sheet_names[0],
    )
    try:
        raw_sales = pd.read_excel(workbook, sheet_name=sales_sheet)
    except Exception as exc:
        raise ValidationError(f"Sheet '{sales_sheet}' tidak dapat dibaca.") from exc

    aggregated, source_rows = parse_sales_sheet(raw_sales)
    panel = build_sales_panel(aggregated, source_rows)

    warnings: list[str] = []
    raw_production = None
    production_candidates = [
        name for name in sheet_names if sheet_keys[name] == PRODUCTION_SHEET_NAME
    ]
    if not production_candidates and len(sheet_names) > 1:
        production_candidates = [sheet_names[1]]
    for sheet_name in production_candidates:
        if sheet_keys[sheet_name] in IGNORED_SHEET_NAMES:
            continue
        try:
            header = pd.read_excel(workbook, sheet_name=sheet_name, nrows=0)
        except Exception:
            continue
        if _has_columns(header, PRODUCTION_REQUIRED_COLUMNS):
            try:
                raw_production = pd.read_excel(workbook, sheet_name=sheet_name)
            except Exception:
                warnings.append(f"Sheet produksi '{sheet_name}' tidak dapat dibaca.")
            break

    panel, production_warnings = attach_production(panel, raw_production)
    all_warnings = warnings + production_warnings
    details = {
        "source_rows": int(source_rows),
        "aggregated_rows": int(len(aggregated)),
        "duplicates": max(0, int(source_rows) - int(len(aggregated))),
        "warnings": list(dict.fromkeys(all_warnings)),
    }
    return panel, details


def validate_workbook(file_stream: BinaryIO, filename: str) -> tuple[pd.DataFrame, list[str]]:
    """Validasi berkas .xlsx dan kembalikan panel harian plus peringatan produksi."""
    panel, details = validate_workbook_detailed(file_stream, filename)
    return panel, details["warnings"]


def canonicalize_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Pastikan skema dataset aktif konsisten setelah dibaca dari cache."""
    required = {
        COL_DATE,
        COL_VARIAN,
        COL_UKURAN,
        COL_JUMLAH,
        COL_BUTIR,
        COL_STOK_HABIS,
        COL_PRODUKSI_TOTAL,
        COL_SISA_TOTAL,
    }
    missing = required.difference(panel.columns)
    if missing:
        raise ValidationError("Dataset aktif rusak, kolom hilang: " + ", ".join(sorted(missing)))

    result = panel.copy()
    result[COL_DATE] = pd.to_datetime(result[COL_DATE], errors="coerce").dt.date
    result = result.dropna(subset=[COL_DATE]).reset_index(drop=True)
    for column in (COL_JUMLAH, COL_BUTIR, COL_STOK_HABIS, COL_PRODUKSI_TOTAL, COL_SISA_TOTAL):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if SOURCE_ROWS_COLUMN not in result.columns:
        result[SOURCE_ROWS_COLUMN] = len(result)
    result[SOURCE_ROWS_COLUMN] = pd.to_numeric(
        result[SOURCE_ROWS_COLUMN], errors="coerce"
    ).fillna(len(result))
    return result


def save_active_dataset(panel: pd.DataFrame) -> Path:
    """Simpan panel ke Parquet; fallback pickle bila pyarrow belum terpasang."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = canonicalize_panel(panel)
    try:
        payload.to_parquet(ACTIVE_DATASET_PATH, index=False)
    except Exception:
        ACTIVE_DATASET_PATH.write_bytes(
            pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        )
    return ACTIVE_DATASET_PATH


def load_active_dataset() -> pd.DataFrame | None:
    if not ACTIVE_DATASET_PATH.exists():
        return None
    try:
        frame = pd.read_parquet(ACTIVE_DATASET_PATH)
    except Exception:
        try:
            frame = pickle.loads(ACTIVE_DATASET_PATH.read_bytes())
        except Exception as exc:
            raise ValidationError(
                "Cache dataset aktif rusak. Silakan unggah kembali berkas Excel."
            ) from exc
    return canonicalize_panel(frame)


def merge_active_panels(
    active: pd.DataFrame | None, incoming: pd.DataFrame, mode: str = "append"
) -> tuple[pd.DataFrame, dict]:
    normalized_mode = str(mode or "").strip().lower()
    if normalized_mode not in ("append", "replace"):
        raise ValidationError("Mode unggah tidak dikenali.")

    fresh = canonicalize_panel(incoming)
    fresh_dates = set(fresh[COL_DATE].unique())
    fresh_source_rows = int(pd.to_numeric(fresh[SOURCE_ROWS_COLUMN], errors="coerce").fillna(0).iloc[0])

    if active is None or active.empty or normalized_mode == "replace":
        details = {
            "mode": normalized_mode,
            "tanggal_diperbarui": 0,
            "tanggal_ditambahkan": len(fresh_dates),
            "tanggal_dipertahankan": 0,
            "warnings": [],
        }
        return fresh, details

    previous = canonicalize_panel(active)
    previous_dates = set(previous[COL_DATE].unique())
    updated_dates = previous_dates & fresh_dates
    added_dates = fresh_dates - previous_dates
    kept = previous[~previous[COL_DATE].isin(updated_dates)].copy()
    previous_source_rows = int(
        pd.to_numeric(kept[SOURCE_ROWS_COLUMN], errors="coerce").fillna(0).iloc[0]
    ) if not kept.empty else 0

    combined = pd.concat([kept, fresh], ignore_index=True)
    aggregated = (
        combined.groupby([COL_DATE, COL_VARIAN, COL_UKURAN], as_index=False, sort=False)[
            COL_JUMLAH
        ]
        .sum()
        .reset_index(drop=True)
    )
    rebuilt = build_sales_panel(aggregated, previous_source_rows + fresh_source_rows)

    production = (
        combined[[COL_DATE, COL_PRODUKSI_TOTAL, COL_SISA_TOTAL]]
        .drop_duplicates(subset=[COL_DATE], keep="last")
        .rename(
            columns={
                COL_PRODUKSI_TOTAL: PRODUCTION_REQUIRED_COLUMNS[1],
                COL_SISA_TOTAL: PRODUCTION_REQUIRED_COLUMNS[2],
            }
        )
    )
    rebuilt, production_warnings = attach_production(rebuilt, production)
    details = {
        "mode": normalized_mode,
        "tanggal_diperbarui": len(updated_dates),
        "tanggal_ditambahkan": len(added_dates),
        "tanggal_dipertahankan": len(previous_dates - fresh_dates),
        "warnings": production_warnings,
    }
    return rebuilt, details


def get_dataset_status(panel: pd.DataFrame | None) -> dict | None:
    if panel is None or panel.empty:
        return None
    dates = sorted(panel[COL_DATE].unique())
    return {
        "hari_operasional": len(dates),
        "tanggal_mulai": dates[0],
        "tanggal_akhir": dates[-1],
        "total_baris": int(panel[SOURCE_ROWS_COLUMN].iloc[0]),
        "total_butir": float(panel[COL_BUTIR].sum()),
        "hari_stok_habis": int(
            panel.loc[panel[COL_STOK_HABIS].eq(1), COL_DATE].nunique()
        ),
        "jumlah_kombinasi": int(panel[[COL_VARIAN, COL_UKURAN]].drop_duplicates().shape[0]),
    }


def dataset_metrics(panel: pd.DataFrame | None) -> dict | None:
    status = get_dataset_status(panel)
    if not status:
        return None
    total_porsi = float(pd.to_numeric(panel[COL_JUMLAH], errors="coerce").fillna(0).sum())
    hari = max(1, int(status["hari_operasional"]))
    persentase = round(float(status["hari_stok_habis"]) / hari * 100, 1)
    return {**status, "total_porsi": total_porsi, "persentase_stok_habis": persentase}


def recent_transactions(panel: pd.DataFrame | None, limit: int = 10) -> list[dict]:
    if panel is None or panel.empty:
        return []
    frame = canonicalize_panel(panel)
    amounts = pd.to_numeric(frame[COL_JUMLAH], errors="coerce").fillna(0.0)
    sold = frame.loc[amounts > 0].copy()
    if sold.empty:
        return []
    sold["_urutan_varian"] = sold[COL_VARIAN].map(VARIAN_TO_CODE)
    sold["_urutan_ukuran"] = sold[COL_UKURAN].map(UKURAN_TO_CODE)
    sold = sold.sort_values(
        [COL_DATE, "_urutan_varian", "_urutan_ukuran"],
        ascending=[False, True, True],
    ).head(max(0, int(limit)))

    rows: list[dict] = []
    for _, row in sold.iterrows():
        stock = row[COL_STOK_HABIS]
        status_stok = "Tidak diketahui"
        if pd.notna(stock) and int(stock) == 1:
            status_stok = "Stok habis"
        elif pd.notna(stock) and int(stock) == 0:
            status_stok = "Stok tersedia"
        rows.append(
            {
                "tanggal": row[COL_DATE],
                "varian": row[COL_VARIAN],
                "ukuran": row[COL_UKURAN],
                "porsi": float(row[COL_JUMLAH]),
                "butir": float(row[COL_BUTIR]),
                "status_stok": status_stok,
            }
        )
    return rows


def next_operational_date(panel: pd.DataFrame) -> date:
    dates = sorted(panel[COL_DATE].unique())
    if not dates:
        raise ValidationError("Dataset aktif kosong.")
    return dates[-1] + timedelta(days=1)


def summary_by_variant(panel: pd.DataFrame) -> pd.DataFrame:
    result = (
        panel.groupby(COL_VARIAN, as_index=False)
        .agg(total_porsi=(COL_JUMLAH, "sum"), total_butir=(COL_BUTIR, "sum"))
    )
    total = result["total_butir"].sum()
    result["persentase"] = result["total_butir"] / total * 100 if total > 0 else 0.0
    result["_order"] = result[COL_VARIAN].map(VARIAN_TO_CODE)
    result = result.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return result


def build_template_workbook() -> io.BytesIO:
    """Buat workbook baku dua sheet sesuai template_dimsum_serasa."""
    workbook = Workbook()
    sales = workbook.active
    sales.title = "Penjualan"
    sales.append(list(SALES_REQUIRED_COLUMNS))
    examples = [
        (date(2026, 4, 3), "Original", "M", 10),
        (date(2026, 4, 3), "Original", "L", 6),
        (date(2026, 4, 3), "Mentai Nori", "XL", 4),
    ]
    for row in examples:
        sales.append(list(row))

    butir_per_tanggal: dict[date, int] = {}
    for current_date, _variant, size, amount in examples:
        butir_per_tanggal[current_date] = (
            butir_per_tanggal.get(current_date, 0) + int(amount) * PCS_PER_PORSI[size]
        )

    production = workbook.create_sheet("Produksi")
    production.append(list(PRODUCTION_REQUIRED_COLUMNS))
    for current_date in sorted(butir_per_tanggal):
        penjualan = butir_per_tanggal[current_date]
        sisa = 8
        production.append([current_date, penjualan + sisa, sisa])

    for sheet in (sales, production):
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_view.showGridLines = False
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="134E4A")
            cell.alignment = Alignment(horizontal="center", vertical="center")
        sheet.row_dimensions[1].height = 26
        for column_cells in sheet.columns:
            width = max(len(str(cell.value or "")) for cell in column_cells) + 4
            sheet.column_dimensions[column_cells[0].column_letter].width = min(
                max(width, 14), 24
            )

    sales["A1"].comment = Comment("Tanggal transaksi. Format ISO 2026-04-03 paling aman.", "Dimsum Serasa")
    sales["B1"].comment = Comment("Pilih salah satu varian yang terdaftar.", "Dimsum Serasa")
    sales["C1"].comment = Comment("M = 4, L = 6, XL = 8, Duo = 6, Trio = 8 butir.", "Dimsum Serasa")
    sales["D1"].comment = Comment("Jumlah penjualan dalam porsi, bukan butir.", "Dimsum Serasa")
    production["A1"].comment = Comment("Satu baris per tanggal yang ada di penjualan.", "Dimsum Serasa")
    production["B1"].comment = Comment("Total butir adonan yang dimasak pada hari itu.", "Dimsum Serasa")
    production["C1"].comment = Comment("Sisa butir setelah produksi. Kosongkan jika tidak diketahui.", "Dimsum Serasa")

    sales_variants = DataValidation(
        type="list",
        formula1='"Original,Mentai Nori,Mentai Cheese,Spicy BBQ,Mix,Dimsum Goreng"',
        allow_blank=True,
    )
    sales_sizes = DataValidation(
        type="list", formula1='"M,L,XL,Duo,Trio"', allow_blank=True
    )
    sales_dates = DataValidation(
        type="date",
        operator="between",
        formula1="DATE(2000,1,1)",
        formula2="DATE(2100,12,31)",
        allow_blank=True,
    )
    sales_amounts = DataValidation(
        type="decimal", operator="greaterThanOrEqual", formula1="0", allow_blank=True
    )
    for validation in (sales_variants, sales_sizes, sales_dates, sales_amounts):
        sales.add_data_validation(validation)
    sales_variants.add("B2:B6000")
    sales_sizes.add("C2:C6000")
    sales_dates.add("A2:A6000")
    sales_amounts.add("D2:D6000")

    production_dates = DataValidation(
        type="date",
        operator="between",
        formula1="DATE(2000,1,1)",
        formula2="DATE(2100,12,31)",
        allow_blank=True,
    )
    production_totals = DataValidation(
        type="decimal", operator="greaterThanOrEqual", formula1="0", allow_blank=True
    )
    for validation in (production_dates, production_totals):
        production.add_data_validation(validation)
    production_dates.add("A2:A1000")
    production_totals.add("B2:C1000")

    buffer = io.BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    return buffer


def build_filled_template_workbook() -> io.BytesIO:
    """Buat salinan template yang sudah terisi data contoh 208 hari."""
    if not EXAMPLE_DATASET_PATH.exists():
        raise FileNotFoundError(f"Data contoh tidak ditemukan: {EXAMPLE_DATASET_PATH}")

    workbook = load_workbook(build_template_workbook())
    sales = workbook["Penjualan"]
    production = workbook["Produksi"]
    for sheet in (sales, production):
        if sheet.max_row > 1:
            sheet.delete_rows(2, sheet.max_row - 1)

    source_sales = pd.read_excel(EXAMPLE_DATASET_PATH, sheet_name="Penjualan")
    source_production = pd.read_excel(EXAMPLE_DATASET_PATH, sheet_name="Produksi")
    for row in source_sales[list(SALES_REQUIRED_COLUMNS)].itertuples(index=False, name=None):
        sales.append([None if pd.isna(value) else value for value in row])
    for row in source_production[list(PRODUCTION_REQUIRED_COLUMNS)].itertuples(
        index=False, name=None
    ):
        production.append([None if pd.isna(value) else value for value in row])

    for sheet in (sales, production):
        sheet.auto_filter.ref = sheet.dimensions

    if "Petunjuk" in workbook.sheetnames:
        guide = workbook["Petunjuk"]
    else:
        guide = workbook.create_sheet("Petunjuk")
        guide.append(["Topik", "Penjelasan"])
        guide.column_dimensions["A"].width = 26
        guide.column_dimensions["B"].width = 100
    guide.append(
        (
            "Template terisi otomatis",
            "Sheet Penjualan dan Produksi sudah berisi 208 hari data contoh. "
            "Unggah berkas ini untuk langsung mencoba validasi dan prediksi.",
        )
    )

    buffer = io.BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    return buffer
