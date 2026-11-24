import pandas as pd
import numpy as np
import os
import openpyxl

from .config import (
    VARIAN_TO_CODE,
    UKURAN_TO_CODE,
    PCS_PER_PORSI,
    DIMSUM_GORENG_RELEASE,
    DATA_PATH,
    ACTIVE_DATASET_PATH,
    MAX_UPLOAD_SIZE_BYTES,
)


def normalize_varian(value):
    """Normalize varian name to canonical form."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return VARIAN_TO_CODE.get(key)


def normalize_ukuran(value):
    """Normalize ukuran name to canonical form."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return UKURAN_TO_CODE.get(key)


def get_pcs_per_ukuran(ukuran_code):
    """Get pcs_per_orsi for ukuran code."""
    return PCS_PER_PORSI.get(ukuran_code, 1)


def _nonnegative_integer_values(values):
    numeric = pd.to_numeric(values, errors="coerce")
    is_boolean = values.map(lambda value: isinstance(value, (bool, np.bool_)))
    valid = (
        numeric.notna()
        & ~numeric.isin([np.inf, -np.inf])
        & numeric.ge(0)
        & numeric.mod(1).eq(0)
        & ~is_boolean
    )
    return numeric, valid.fillna(False)


def backup_active_dataset():
    """Create a timestamped backup before replacing the active dataset."""
    import shutil
    import tempfile
    from datetime import datetime, timezone

    if not os.path.isfile(ACTIVE_DATASET_PATH):
        return None

    backup_dir = os.path.join(os.path.dirname(ACTIVE_DATASET_PATH) or ".", "backups")
    os.makedirs(backup_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = os.path.join(backup_dir, f"active_dataset_{timestamp}.parquet")
    staged_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".parquet",
            dir=backup_dir,
            delete=False,
        ) as staged_file:
            staged_path = staged_file.name
        shutil.copy2(ACTIVE_DATASET_PATH, staged_path)
        os.replace(staged_path, backup_path)
    finally:
        if staged_path and os.path.exists(staged_path):
            os.unlink(staged_path)

    return backup_path


def baca_dan_validasi_excel(filepath):
    """
    Baca file Excel (penjualan & produksi sheet), validasi ketat,
    dan return panel harian yang sudah dibersihkan.

    Parameters:
        filepath: path ke file .xlsx

    Returns:
        panel: DataFrame yang sudah divalidasi dan dibersihkan
        warning_messages: list of warning strings (non-blocking)
    """
    warnings = []

    # ===== Validasi file =====
    if not filepath or not os.path.exists(filepath):
        warnings.append("❌ File tidak ditemukan.")
        return pd.DataFrame(), warnings

    # Cek ekstensi
    ext = os.path.splitext(filepath)[1].lower()
    if ext != ".xlsx":
        warnings.append(f"❌ Ekstensi file {ext} tidak didukung, harap unggah .xlsx.")
        return pd.DataFrame(), warnings

    # Cek ukuran file (< 16 MB)
    file_size_bytes = os.path.getsize(filepath)
    if file_size_bytes > MAX_UPLOAD_SIZE_BYTES:
        file_size_mb = file_size_bytes / (1024 * 1024)
        warnings.append(f"❌ File melebihi batas 16 MB (sekarang: {file_size_mb:.1f} MB).")
        return pd.DataFrame(), warnings

    # Baca workbook untuk melihat sheet names
    xl = pd.ExcelFile(filepath)
    sheet_names = [str(name) for name in xl.sheet_names]
    warnings.append(f"📋 Sheet tersedia: {', '.join(sheet_names)}")
    xl.close()

    # ===== Baca sheet Penjualan =====
    penjualan_df = pd.DataFrame()
    produksi_df = pd.DataFrame()

    # Cari sheet name case-insensitive yang sesuai "penjualan"
    penjualan_sheet_idx = None
    for i, s in enumerate(sheet_names):
        if s.lower() == "penjualan":
            penjualan_sheet_idx = i
            break

    if penjualan_sheet_idx is not None:
        penjualan_df = pd.read_excel(filepath, sheet_name=sheet_names[penjualan_sheet_idx])
        penjualan_df.columns = [str(column).strip().lower() for column in penjualan_df.columns]
    else:
        warnings.append("⚠️ Sheet 'penjualan' tidak ditemukan, menggunakan sheet indeks 0.")
        if len(sheet_names) > 0:
            penjualan_df = pd.read_excel(filepath, sheet_name=sheet_names[0])

    produksi_sheet = next(
        (name for name in sheet_names if name.strip().lower() == "produksi"),
        None,
    )
    if produksi_sheet is not None:
        produksi_df = pd.read_excel(filepath, sheet_name=produksi_sheet)
        produksi_df.columns = [str(column).strip().lower() for column in produksi_df.columns]
    else:
        warnings.append(
            "❌ Sheet 'produksi' wajib diisi untuk mencatat Total dan Sisa setiap tanggal."
        )
        return pd.DataFrame(), warnings

    # ===== Normalisasi kolom Penjualan =====
    col_map_penjualan = {}
    for col in penjualan_df.columns:
        col_lower = str(col).strip().lower()
        if col_lower in ("tanggal", "tgl", "date"):
            col_map_penjualan[col] = "Tanggal"
        elif col_lower in ("varian", "menu", "produk", "rasa"):
            col_map_penjualan[col] = "Varian"
        elif col_lower in ("size", "ukuran", "porsi"):
            col_map_penjualan[col] = "Ukuran"
        elif col_lower in ("terjual", "jumlah", "qty"):
            col_map_penjualan[col] = "Jumlah"
        else:
            col_map_penjualan[col] = col

    penjualan_df = penjualan_df.rename(columns=col_map_penjualan)

    # Pastikan kolom yang wajib ada
    required_penjualan = ["Tanggal", "Varian", "Ukuran", "Jumlah"]
    for rc in required_penjualan:
        if rc not in penjualan_df.columns:
            warnings.append(f"❌ Kolom wajib '{rc}' tidak ditemukan di sheet Penjualan.")
            return pd.DataFrame(), warnings

    # ===== Normalisasi kolom Produksi =====
    if not produksi_df.empty:
        col_map_produksi = {}
        for col in produksi_df.columns:
            col_lower = str(col).strip().lower()
            if col_lower in ("tanggal", "tgl"):
                col_map_produksi[col] = "Tanggal"
            elif col_lower in ("total",):
                col_map_produksi[col] = "Total"
            elif col_lower in ("sisa",):
                col_map_produksi[col] = "Sisa"
            else:
                col_map_produksi[col] = col

        produksi_df = produksi_df.rename(columns=col_map_produksi)

        required_produksi = ["Tanggal", "Total", "Sisa"]
        for rc in required_produksi:
            if rc not in produksi_df.columns:
                warnings.append(f"❌ Kolom wajib '{rc}' tidak ditemukan di sheet Produksi.")
                return pd.DataFrame(), warnings

    # ===== Konversi tanggal =====
    try:
        penjualan_df["Tanggal"] = pd.to_datetime(
            penjualan_df["Tanggal"], format="mixed", errors="coerce"
        ).dt.normalize()
        penjualan_df = penjualan_df.dropna(subset=["Tanggal"])
    except Exception:
        warnings.append("❌ Gagal mengonversi kolom Tanggal di Penjualan.")
        return pd.DataFrame(), warnings

    if not produksi_df.empty:
        try:
            produksi_df["Tanggal"] = pd.to_datetime(
                produksi_df["Tanggal"], format="mixed", errors="coerce"
            ).dt.normalize()
            produksi_df = produksi_df.dropna(subset=["Tanggal"])
        except Exception:
            warnings.append("❌ Gagal mengonversi kolom Tanggal di Produksi.")
            return pd.DataFrame(), warnings

    # ===== Validasi varian & ukuran =====
    penjualan_df["Varian_Kode"] = penjualan_df["Varian"].apply(normalize_varian)
    penjualan_df["Ukuran_Kode"] = penjualan_df["Ukuran"].apply(normalize_ukuran)

    # Filter varian/ukuran tidak valid
    valid_mask = penjualan_df["Varian_Kode"].notna() & penjualan_df["Ukuran_Kode"].notna()
    invalid_count = (~valid_mask).sum()
    if invalid_count > 0:
        warnings.append(f"⚠️ {invalid_count} baris memiliki varian/ukuran tidak valid dan dibuang.")

    penjualan_df = penjualan_df[valid_mask].copy()

    # ===== Validasi Jumlah (bilangan bulat nol atau lebih) =====
    jumlah_numeric, valid_quantity_mask = _nonnegative_integer_values(
        penjualan_df["Jumlah"]
    )
    invalid_quantity_count = int((~valid_quantity_mask).sum())
    if invalid_quantity_count:
        warnings.append(
            f"⚠️ {invalid_quantity_count} baris dengan Jumlah bukan bilangan bulat "
            "nol atau lebih dibuang."
        )
    penjualan_df = penjualan_df.loc[valid_quantity_mask].copy()
    penjualan_df["Jumlah"] = jumlah_numeric.loc[valid_quantity_mask].astype("int64")

    # ===== Hitung butir dari Jumlah * pcs_per_porsi =====
    penjualan_df["pcs_per_porsi"] = penjualan_df["Ukuran_Kode"].map(PCS_PER_PORSI).fillna(1)
    penjualan_df["Jumlah_Butir"] = penjualan_df["Jumlah"] * penjualan_df["pcs_per_porsi"]

    # ===== Handle Dimsum Goreng sebelum rilis 2026-04-03 =====
    # Keluarkan Dimsum Goreng sebelum 2026-04-03 (isi 0 untuk combo tersedia)
    dimsum_goreng_mask = (
        (penjualan_df["Varian_Kode"] == "Dimsum Goreng")
        & (penjualan_df["Tanggal"] < pd.Timestamp(DIMSUM_GORENG_RELEASE))
    )

    if dimsum_goreng_mask.any():
        # Catat warning
        affected_days = dimsum_goreng_mask[dimsum_goreng_mask].index.tolist()
        warnings.append(f"🚫 Dimsum Goreng dihapus sebelum rilis {DIMSUM_GORENG_RELEASE}: {len(affected_days)} baris.")

        # Untuk hari-hari tersebut, jika varian adalah Dimsum Goreng, isi Jumlah_Butir dengan 0
        # tapi hanya untuk kombinasi yang "tersedia" (artinya sudah terdaftar di panel)
        # Untuk sekarang, kita hanya menghapus baris-baris tersebut
        penjualan_df = penjualan_df[~dimsum_goreng_mask].copy()

    if penjualan_df.empty:
        warnings.append("⚠️ Tidak ada baris penjualan valid setelah validasi.")
        return pd.DataFrame(), warnings

    # ===== Panel Harian: Jumlahkan baris duplikat (Tanggal, Varian, Ukuran) =====
    panel = (
        penjualan_df.groupby(["Tanggal", "Varian_Kode", "Ukuran_Kode"], as_index=False)
        .agg({"Jumlah": "sum", "Jumlah_Butir": "sum"})
        .rename(columns={"Varian_Kode": "Varian", "Ukuran_Kode": "Ukuran"})
    )

    # Lengkapi setiap tanggal operasional dengan seluruh kombinasi yang tersedia.
    # Mix hanya tersedia dalam ukuran Duo/Trio; varian lain memiliki M/L/XL.
    operational_dates = panel["Tanggal"].drop_duplicates().sort_values()
    combinations = [
        (variant, size)
        for variant in dict.fromkeys(VARIAN_TO_CODE.values())
        for size in (("Duo", "Trio") if variant == "Mix" else ("M", "L", "XL"))
    ]
    grid = pd.DataFrame(
        [
            {"Tanggal": date, "Varian": variant, "Ukuran": size}
            for date in operational_dates
            for variant, size in combinations
            if variant != "Dimsum Goreng"
            or date >= pd.Timestamp(DIMSUM_GORENG_RELEASE)
        ]
    )
    panel = grid.merge(panel, on=["Tanggal", "Varian", "Ukuran"], how="left")
    panel[["Jumlah", "Jumlah_Butir"]] = panel[["Jumlah", "Jumlah_Butir"]].fillna(0)
    panel["pcs_per_porsi"] = panel["Ukuran"].map(PCS_PER_PORSI)
    panel["hari_minggu"] = panel["Tanggal"].dt.day_of_week

    # ===== Validasi catatan produksi per tanggal =====
    produksi_harian = pd.DataFrame(columns=["Tanggal", "Total", "Sisa"])
    if not produksi_df.empty:
        total_numeric, valid_total_mask = _nonnegative_integer_values(produksi_df["Total"])
        sisa_numeric, valid_sisa_mask = _nonnegative_integer_values(produksi_df["Sisa"])
        valid_production_mask = (
            valid_total_mask
            & valid_sisa_mask
            & sisa_numeric.le(total_numeric)
        ).fillna(False)
        invalid_production_count = int((~valid_production_mask).sum())
        if invalid_production_count:
            warnings.append(
                f"⚠️ {invalid_production_count} catatan produksi tidak valid "
                "diabaikan."
            )
        produksi_df = produksi_df.loc[valid_production_mask].copy()
        produksi_df["Total"] = total_numeric.loc[valid_production_mask].astype("int64")
        produksi_df["Sisa"] = sisa_numeric.loc[valid_production_mask].astype("int64")
        if not produksi_df.empty:
            produksi_harian = (
                produksi_df.groupby("Tanggal", as_index=False)
                .agg(
                    Total=("Total", lambda values: values.sum(min_count=1)),
                    Sisa=("Sisa", lambda values: values.sum(min_count=1)),
                )
            )
    covered_dates = set(produksi_harian["Tanggal"])
    missing_production_dates = [
        date
        for date in panel["Tanggal"].drop_duplicates()
        if date not in covered_dates
    ]
    if missing_production_dates:
        missing_dates = ", ".join(
            date.strftime("%Y-%m-%d") for date in missing_production_dates
        )
        warnings.append(
            "❌ Catatan Total dan Sisa wajib tersedia untuk setiap tanggal penjualan. "
            f"Tanggal tanpa catatan produksi valid: {missing_dates}."
        )
        return pd.DataFrame(), warnings

    if not produksi_harian.empty:
        penjualan_harian = panel.groupby("Tanggal")["Jumlah_Butir"].sum()
        for date, total, remaining in zip(
            produksi_harian["Tanggal"],
            produksi_harian["Total"],
            produksi_harian["Sisa"],
            strict=True,
        ):
            if pd.notna(total) and pd.notna(remaining):
                total_value = float(total)
                remaining_value = float(remaining)
                terjual = float(penjualan_harian.get(date, 0))
                selisih = total_value - remaining_value
                if selisih != terjual:
                    warnings.append(
                        f"⚠️ {date:%Y-%m-%d}: produksi dikurangi sisa "
                        f"{selisih:g} butir, sedangkan penjualan tercatat {terjual:g} butir."
                    )

        produksi_by_date = produksi_harian.set_index("Tanggal")
        panel["Total"] = panel["Tanggal"].map(produksi_by_date["Total"])
        panel["Sisa"] = panel["Tanggal"].map(produksi_by_date["Sisa"])
        panel["stok_habis"] = np.where(
            panel["Sisa"].notna(),
            (panel["Sisa"] <= 0).astype(float),
            np.nan,
        )

    # ===== Validasi data kosong =====
    if panel.empty:
        warnings.append("⚠️ Panel hasil validasi kosong. Cek format file Excel.")
        return pd.DataFrame(), warnings

    # Urutkan berdasarkan Tanggal
    panel = panel.sort_values("Tanggal").reset_index(drop=True)

    return panel, warnings


def unduh_template(filepath="template_dimsum_serasa.xlsx"):
    """
    Buat file template Excel dengan 2 sheet (Penjualan & Produksi)
    persis seperti template_dimsum_serasa (1).xlsx
    """
    import openpyxl
    from openpyxl.styles import Font

    wb = openpyxl.Workbook()

    # ===== Sheet Penjualan =====
    ws_penjualan = wb.active
    if ws_penjualan is None:
        ws_penjualan = wb.create_sheet("Penjualan")
    else:
        ws_penjualan.title = "Penjualan"

    # Header 3 baris
    headers_penjualan = [
        ["Tanggal", "Varian", "Ukuran", "Jumlah"],
        ["Contoh: 2026-04-03", "Original-M", "4 porsi per butir", ""],
        ["Cat: Dimsum Goreng < 2026-04-03 akan difilter", "", "", ""],
    ]

    for i, row_data in enumerate(headers_penjualan, 1):
        for j, val in enumerate(row_data, 1):
            cell = ws_penjualan.cell(row=i, column=j, value=val)
            cell.font = Font(size=10)

    # Contoh data baris 1 di sheet Penjualan
    ws_penjualan.cell(row=4, column=1, value="2026-04-03").font = Font(bold=True)
    ws_penjualan.cell(row=4, column=2, value="Original").font = Font(bold=True)
    ws_penjualan.cell(row=4, column=3, value="M").font = Font(bold=True)
    ws_penjualan.cell(row=4, column=4, value=4).font = Font(bold=True)

    # ===== Sheet Produksi =====
    ws_produksi = wb.create_sheet("Produksi")

    headers_produksi = [
        ["Tanggal", "Total", "Sisa"],
        ["2026-04-03", 116, 8],
        ["Cat: Total - Sisa harus sama dengan total butir", "", ""],
    ]

    for i, row_data in enumerate(headers_produksi, 1):
        for j, val in enumerate(row_data, 1):
            cell = ws_produksi.cell(row=i, column=j, value=val)
            cell.font = Font(size=10)

    # Contoh data baris 1 di sheet Produksi
    ws_produksi.cell(row=2, column=1, value="2026-04-03").font = Font(bold=True)
    ws_produksi.cell(row=2, column=2, value=116).font = Font(bold=True)
    ws_produksi.cell(row=2, column=3, value=8).font = Font(bold=True)

    wb.save(filepath)
    return filepath


def export_active_excel(output_path=None):
    """
    Ekpor dataset aktif ke file .xlsx
    """
    if output_path is None:
        output_path = os.path.join(DATA_PATH, "active_dataset_export.xlsx")

    if not os.path.exists(ACTIVE_DATASET_PATH):
        # Buat file kosong dengan struktur yang benar
        wb = openpyxl.Workbook()
        wb.save(output_path)
        return output_path

    panel = pd.read_parquet(ACTIVE_DATASET_PATH)
    panel.to_excel(output_path, sheet_name="Data Aktif", index=False)
    return output_path


# Fungsi bantuan untuk Step 3 (Input Manual)
def hitung_stok_habis(sisa):
    """Tandai stok_habis berdasarkan nilai sisa."""
    if sisa is None or sisa == "":
        return np.nan
    elif sisa <= 0:
        return 1
    else:
        return 0


def upsert_manual_day(tanggal_str, qty_by_combo, prod_total=None, prod_sisa=None):
    """
    Replace a day's complete manual sales and optional production record.
    """
    import pandas as pd
    import tempfile

    try:
        tgl = pd.Timestamp(tanggal_str).normalize()
    except (TypeError, ValueError):
        raise ValueError("Format tanggal tidak valid, gunakan YYYY-MM-DD.") from None
    if tgl.day_of_week == 0:
        raise ValueError("Hari Senin adalah hari tutup dan tidak menerima input.")
    if not isinstance(qty_by_combo, list) or not qty_by_combo:
        raise ValueError("Rincian kombinasi penjualan wajib diisi.")

    quantities = {}
    for combo in qty_by_combo:
        if not isinstance(combo, dict):
            raise ValueError("Format rincian kombinasi penjualan tidak valid.")
        variant = normalize_varian(combo.get("varian"))
        size = normalize_ukuran(combo.get("ukuran"))
        if not variant or not size:
            raise ValueError("Varian atau ukuran tidak dikenali.")
        if variant == "Mix":
            valid_size = size in {"Duo", "Trio"}
        else:
            valid_size = size in {"M", "L", "XL"}
        if not valid_size:
            raise ValueError(f"Kombinasi varian–ukuran tidak valid: {variant} · {size}.")

        try:
            raw_quantity = combo.get("qty")
            if raw_quantity is None:
                raise ValueError
            quantity = int(raw_quantity)
        except (TypeError, ValueError):
            raise ValueError("Jumlah porsi harus berupa bilangan bulat.") from None
        if isinstance(raw_quantity, bool) or str(raw_quantity).strip() != str(quantity):
            raise ValueError("Jumlah porsi harus berupa bilangan bulat.")
        if quantity < 0:
            raise ValueError("Jumlah porsi tidak boleh negatif.")

        key = (variant, size)
        if key in quantities:
            raise ValueError(f"Kombinasi {variant} · {size} dikirim lebih dari sekali.")
        quantities[key] = quantity

    if (
        tgl < pd.Timestamp(DIMSUM_GORENG_RELEASE)
        and quantities.get(("Dimsum Goreng", "M"), 0) + quantities.get(("Dimsum Goreng", "L"), 0)
        + quantities.get(("Dimsum Goreng", "XL"), 0) > 0
    ):
        raise ValueError(
            f"Dimsum Goreng belum dirilis sebelum {DIMSUM_GORENG_RELEASE}."
        )

    if prod_total is None or prod_sisa is None:
        raise ValueError("Total produksi dan sisa wajib diisi untuk setiap tanggal.")
    if prod_total < 0 or prod_sisa < 0:
        raise ValueError("Total produksi dan sisa tidak boleh negatif.")
    if prod_sisa > prod_total:
        raise ValueError("Sisa tidak boleh melebihi total produksi.")

    if os.path.exists(ACTIVE_DATASET_PATH):
        panel = pd.read_parquet(ACTIVE_DATASET_PATH)
    else:
        panel = pd.DataFrame()

    if not panel.empty:
        required_columns = {"Tanggal", "Varian", "Ukuran", "Jumlah"}
        missing_columns = required_columns.difference(panel.columns)
        if missing_columns:
            raise ValueError(
                f"Kolom dataset aktif tidak lengkap: {', '.join(sorted(missing_columns))}."
            )
        panel = panel.copy()
        panel["Tanggal"] = pd.to_datetime(panel["Tanggal"], errors="coerce")
        if panel["Tanggal"].isna().any():
            raise ValueError("Dataset aktif memuat tanggal yang tidak valid.")
        panel["Tanggal"] = panel["Tanggal"].dt.normalize()
    else:
        panel = pd.DataFrame(
            columns=[
                "Tanggal",
                "Varian",
                "Ukuran",
                "Jumlah",
                "Jumlah_Butir",
                "stok_habis",
                "Total",
                "Sisa",
                "pcs_per_porsi",
                "hari_minggu",
            ]
        )

    existing_day = panel["Tanggal"].eq(tgl).any()
    panel = panel.loc[panel["Tanggal"] != tgl].copy()
    new_rows = []
    for variant in dict.fromkeys(VARIAN_TO_CODE.values()):
        sizes = ("Duo", "Trio") if variant == "Mix" else ("M", "L", "XL")
        for size in sizes:
            if variant == "Dimsum Goreng" and tgl < pd.Timestamp(DIMSUM_GORENG_RELEASE):
                continue
            portions = quantities.get((variant, size), 0)
            pieces = portions * PCS_PER_PORSI[size]
            new_rows.append(
                {
                    "Tanggal": tgl,
                    "Varian": variant,
                    "Ukuran": size,
                    "Jumlah": portions,
                    "Jumlah_Butir": pieces,
                    "stok_habis": int(prod_sisa == 0),
                    "Total": prod_total,
                    "Sisa": prod_sisa,
                    "pcs_per_porsi": PCS_PER_PORSI[size],
                    "hari_minggu": tgl.day_of_week,
                }
            )

    panel = pd.concat([panel, pd.DataFrame(new_rows)], ignore_index=True)
    panel = panel.sort_values("Tanggal").reset_index(drop=True)
    target_path = ACTIVE_DATASET_PATH
    target_dir = os.path.dirname(target_path) or "."
    os.makedirs(target_dir, exist_ok=True)
    staged_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".parquet",
            dir=target_dir,
            delete=False,
        ) as staged_file:
            staged_path = staged_file.name
        panel.to_parquet(staged_path, index=False)
        os.replace(staged_path, target_path)
    finally:
        if staged_path and os.path.exists(staged_path):
            os.unlink(staged_path)

    action = "diperbarui" if existing_day else "disimpan"
    return f"Rekap {tanggal_str} berhasil {action} ({len(new_rows)} kombinasi)."


def delete_manual_day(tanggal_str):
    """Hapus seluruh baris tanggal tersebut dari active_dataset.parquet."""
    import pandas as pd
    import tempfile

    try:
        tgl = pd.Timestamp(tanggal_str).normalize()
    except (TypeError, ValueError):
        raise ValueError("Format tanggal tidak valid, gunakan YYYY-MM-DD.") from None
    if pd.isna(tgl):
        raise ValueError("Format tanggal tidak valid, gunakan YYYY-MM-DD.")

    if not os.path.exists(ACTIVE_DATASET_PATH):
        raise FileNotFoundError("Dataset aktif belum tersedia.")

    panel = pd.read_parquet(ACTIVE_DATASET_PATH)
    if "Tanggal" not in panel.columns:
        raise RuntimeError("Dataset aktif tidak memiliki kolom Tanggal.")

    dates = pd.to_datetime(panel["Tanggal"], errors="coerce")
    if dates.isna().any():
        raise RuntimeError("Dataset aktif memuat tanggal yang tidak valid.")

    matches = dates.dt.normalize().eq(tgl)
    if not matches.any():
        raise LookupError(f"Tanggal {tgl:%Y-%m-%d} tidak ditemukan di dataset.")

    before_len = len(panel)
    panel = panel.loc[~matches].copy()
    target_dir = os.path.dirname(ACTIVE_DATASET_PATH) or "."
    os.makedirs(target_dir, exist_ok=True)
    staged_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".parquet",
            dir=target_dir,
            delete=False,
        ) as staged_file:
            staged_path = staged_file.name
        panel.to_parquet(staged_path, index=False)
        os.replace(staged_path, ACTIVE_DATASET_PATH)
    finally:
        if staged_path and os.path.exists(staged_path):
            os.unlink(staged_path)

    return (
        f"✅ Data tanggal {tgl:%Y-%m-%d} berhasil dihapus "
        f"({before_len} -> {len(panel)} baris)"
    )