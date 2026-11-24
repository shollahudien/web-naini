import os
import re
import tempfile
import unittest
import warnings
from unittest.mock import patch

import pandas as pd
from werkzeug.security import generate_password_hash

os.environ.update(
    {
        "APP_ENV": "testing",
        "FLASK_SECRET_KEY": "test-only-flask-secret",
        "ADMIN_USERNAME": "test-admin",
        "ADMIN_PASSWORD_HASH": generate_password_hash("test-only-password"),
    }
)

import app as app_module
import core.preprocessing as preprocessing
from core.config import PCS_PER_PORSI, VARIAN_TO_CODE
from core.preprocessing import (
    baca_dan_validasi_excel,
    unduh_template,
    upsert_manual_day,
)

TEST_CSRF_TOKEN = "test-csrf-token"


def authenticated_test_client():
    client = app_module.app.test_client()
    with client.session_transaction() as session:
        session["admin_authenticated"] = True
        session["csrf_token"] = TEST_CSRF_TOKEN
    client.environ_base["HTTP_X_CSRF_TOKEN"] = TEST_CSRF_TOKEN
    return client


def manual_combinations(values=None):
    values = values or {}
    return [
        {
            "varian": variant,
            "ukuran": size,
            "qty": values.get((variant, size), 0),
        }
        for variant in dict.fromkeys(VARIAN_TO_CODE.values())
        for size in (("Duo", "Trio") if variant == "Mix" else ("M", "L", "XL"))
    ]


class AppSecurityTests(unittest.TestCase):
    def test_login_csrf_authentication_and_safe_redirect(self):
        with app_module.app.test_client() as client:
            protected_page = client.get("/")
            self.assertEqual(protected_page.status_code, 302)
            self.assertIn("/login", protected_page.location)
            status_response = client.get("/status-latih")
            self.assertEqual(status_response.status_code, 401)
            self.assertEqual(client.post("/reset").status_code, 401)

            login_page = client.get("/login")
            token_match = re.search(rb'name="csrf_token" value="([^"]+)"', login_page.data)
            if token_match is None:
                self.fail("Login form did not render a CSRF token.")
            csrf_token = token_match.group(1).decode()

            csrf_failure = client.post(
                "/login",
                data={"username": "test-admin", "password": "test-only-password"},
            )
            self.assertEqual(csrf_failure.status_code, 403)

            invalid_login = client.post(
                "/login",
                data={
                    "csrf_token": csrf_token,
                    "username": "test-admin",
                    "password": "wrong-password",
                },
            )
            self.assertEqual(invalid_login.status_code, 401)

            login_response = client.post(
                "/login",
                data={
                    "csrf_token": csrf_token,
                    "username": "test-admin",
                    "password": "test-only-password",
                    "next": "//example.org/",
                },
            )
            self.assertEqual(login_response.status_code, 302)
            self.assertEqual(login_response.location, "/")
            self.assertEqual(client.get("/login").status_code, 302)

            authenticated_page = client.get("/latih")
            self.assertEqual(authenticated_page.status_code, 200)
            csrf_token_match = re.search(
                rb'<meta name="csrf-token" content="([^"]+)"',
                authenticated_page.data,
            )
            if csrf_token_match is None:
                self.fail("Authenticated page did not render a CSRF token.")
            authenticated_csrf_token = csrf_token_match.group(1).decode()
            self.assertNotEqual(authenticated_csrf_token, csrf_token)
            csrf_failure = client.post("/reset")
            self.assertEqual(csrf_failure.status_code, 403)
            logout_response = client.post(
                "/logout",
                headers={"X-CSRF-Token": authenticated_csrf_token},
            )
            self.assertEqual(logout_response.status_code, 302)
            self.assertEqual(client.get("/latih").status_code, 302)


class ManualInputTests(unittest.TestCase):
    def test_manual_update_replaces_existing_day_and_preserves_units(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-manual-test-") as root:
            target = os.path.join(root, "active.parquet")
            pd.DataFrame(
                [
                    {
                        "Tanggal": pd.Timestamp("2026-06-02"),
                        "Varian": "Original",
                        "Ukuran": "M",
                        "Jumlah": 2,
                        "Jumlah_Butir": 8,
                        "Total": 100,
                        "Sisa": 92,
                        "stok_habis": 0,
                    }
                ]
            ).to_parquet(target, index=False)
            with patch.object(preprocessing, "ACTIVE_DATASET_PATH", target):
                message = upsert_manual_day(
                    "2026-06-02",
                    manual_combinations({("Original", "M"): 3, ("Mix", "Duo"): 2}),
                    prod_total=120,
                    prod_sisa=80,
                )

            panel = pd.read_parquet(target)
            original_m = panel.loc[
                (panel["Varian"] == "Original") & (panel["Ukuran"] == "M")
            ].iloc[0]
            mix_duo = panel.loc[
                (panel["Varian"] == "Mix") & (panel["Ukuran"] == "Duo")
            ].iloc[0]
            self.assertIn("diperbarui", message)
            self.assertEqual(len(panel), 17)
            self.assertEqual((original_m["Jumlah"], original_m["Jumlah_Butir"]), (3, 12))
            self.assertEqual((mix_duo["Jumlah"], mix_duo["Jumlah_Butir"]), (2, 12))
            self.assertTrue((panel["Total"] == 120).all())
            self.assertTrue((panel["Sisa"] == 80).all())
            self.assertTrue((panel["stok_habis"] == 0).all())

    def test_manual_stockout_uses_actual_remaining_and_validates_production(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-manual-test-") as root:
            target = os.path.join(root, "active.parquet")
            with patch.object(preprocessing, "ACTIVE_DATASET_PATH", target):
                upsert_manual_day(
                    "2026-06-02",
                    manual_combinations({("Original", "M"): 1}),
                    prod_total=20,
                    prod_sisa=0,
                )
                panel = pd.read_parquet(target)
                self.assertTrue((panel["stok_habis"] == 1).all())
                with self.assertRaisesRegex(ValueError, "wajib diisi"):
                    upsert_manual_day(
                        "2026-06-03",
                        manual_combinations(),
                        prod_total=20,
                    )

    def test_manual_route_accepts_mix_sizes_and_reports_validation_as_error(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-manual-test-") as root:
            target = os.path.join(root, "active.parquet")
            form_values = []
            for combo in manual_combinations({("Mix", "Duo"): 2}):
                form_values.extend(
                    [f"{combo['varian']}__{combo['ukuran']}", str(combo["qty"])]
                )
            with patch.object(app_module, "ACTIVE_DATASET_PATH", target), patch.object(
                preprocessing, "ACTIVE_DATASET_PATH", target
            ):
                with authenticated_test_client() as client:
                    response = client.post(
                        "/input-manual",
                        data={
                            "tanggal": "2026-06-02",
                            "qty_by_combo[]": form_values,
                            "prod_total": "120",
                            "prod_sisa": "80",
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.get_json()["success"])
                    panel = pd.read_parquet(target)
                    mix_duo = panel.loc[
                        (panel["Varian"] == "Mix") & (panel["Ukuran"] == "Duo")
                    ].iloc[0]
                    self.assertEqual(mix_duo["Jumlah_Butir"], 2 * PCS_PER_PORSI["Duo"])

                    response = client.post(
                        "/input-manual",
                        data={
                            "tanggal": "2026-06-02",
                            "qty_by_combo[]": form_values,
                        },
                    )
                    self.assertEqual(response.status_code, 409)

                    replacement_values = form_values.copy()
                    mix_index = replacement_values.index("Mix__Duo")
                    replacement_values[mix_index + 1] = "1"
                    response = client.post(
                        "/input-manual",
                        data={
                            "tanggal": "2026-06-02",
                            "edit_date": "2026-06-02",
                            "qty_by_combo[]": replacement_values,
                            "prod_total": "120",
                            "prod_sisa": "80",
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                    panel = pd.read_parquet(target)
                    mix_duo = panel.loc[
                        (panel["Varian"] == "Mix") & (panel["Ukuran"] == "Duo")
                    ].iloc[0]
                    self.assertEqual(mix_duo["Jumlah"], 1)
                    self.assertEqual(mix_duo["Jumlah_Butir"], PCS_PER_PORSI["Duo"])

                    historical_values = form_values.copy()
                    goreng_index = historical_values.index("Dimsum Goreng__M")
                    historical_values[goreng_index + 1] = "1"
                    response = client.post(
                        "/input-manual",
                        data={
                            "tanggal": "2026-03-31",
                            "qty_by_combo[]": historical_values,
                        },
                    )
                    self.assertEqual(response.status_code, 400)
                    self.assertNotIn("success", response.get_json())

    def test_edit_page_prefills_existing_daily_values(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-manual-test-") as root:
            target = os.path.join(root, "active.parquet")
            pd.DataFrame(
                [
                    {
                        "Tanggal": pd.Timestamp("2026-06-02"),
                        "Varian": "Original",
                        "Ukuran": "M",
                        "Jumlah": 2,
                        "Jumlah_Butir": 8,
                        "Total": 120,
                        "Sisa": 80,
                    }
                ]
            ).to_parquet(target, index=False)
            with patch.object(app_module, "ACTIVE_DATASET_PATH", target):
                with authenticated_test_client() as client:
                    response = client.get("/input-manual?edit=2026-06-02")

            html = response.get_data(as_text=True)
            self.assertEqual(response.status_code, 200)
            self.assertIn("value=\"2\" inputmode=\"numeric\" data-qty", html)
            self.assertIn("name=\"prod_total\" min=\"0\" step=\"1\" value=\"120\"", html)
            self.assertIn("name=\"prod_sisa\" min=\"0\" step=\"1\" value=\"80\"", html)
            self.assertIn('name="prod_total" min="0" step="1" value="120" inputmode="numeric" required', html)
            self.assertIn('name="prod_sisa" min="0" step="1" value="80" inputmode="numeric" required', html)

    def test_manual_entry_requires_production_total_and_remaining(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-manual-test-") as root:
            target = os.path.join(root, "active.parquet")
            form_values = []
            for combo in manual_combinations():
                form_values.extend([f"{combo['varian']}__{combo['ukuran']}", str(combo["qty"])])

            with patch.object(app_module, "ACTIVE_DATASET_PATH", target), patch.object(
                preprocessing, "ACTIVE_DATASET_PATH", target
            ):
                with authenticated_test_client() as client:
                    response = client.post(
                        "/input-manual",
                        data={
                            "tanggal": "2026-06-02",
                            "qty_by_combo[]": form_values,
                        },
                    )

        self.assertEqual(response.status_code, 400)
        self.assertIn("wajib diisi", response.get_json()["error"])
        self.assertFalse(os.path.exists(target))

    def test_delete_route_removes_all_rows_for_calendar_date(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-manual-test-") as root:
            target = os.path.join(root, "active.parquet")
            pd.DataFrame(
                [
                    {"Tanggal": pd.Timestamp("2026-06-02 14:30"), "Jumlah": 1},
                    {"Tanggal": pd.Timestamp("2026-06-02"), "Jumlah": 2},
                    {"Tanggal": pd.Timestamp("2026-06-03"), "Jumlah": 3},
                ]
            ).to_parquet(target, index=False)
            with patch.object(preprocessing, "ACTIVE_DATASET_PATH", target):
                with authenticated_test_client() as client:
                    response = client.post("/input-manual/hapus/2026-06-02")
                    missing_response = client.post("/input-manual/hapus/2026-06-04")
                    invalid_response = client.post("/input-manual/hapus/tanggal-salah")

            payload = response.get_json()
            self.assertEqual(response.status_code, 200)
            self.assertTrue(payload["success"])
            self.assertEqual(len(pd.read_parquet(target)), 1)
            self.assertEqual(
                missing_response.status_code,
                404,
            )
            self.assertFalse(missing_response.get_json()["success"])
            self.assertEqual(invalid_response.status_code, 400)
            self.assertFalse(invalid_response.get_json()["success"])


class ExcelTemplateImportTests(unittest.TestCase):
    def test_generated_template_imports_case_insensitive_production_sheet(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "template.xlsx")
            unduh_template(filepath)

            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                panel, messages = baca_dan_validasi_excel(filepath)

        self.assertFalse(panel.empty)
        self.assertEqual(panel["Tanggal"].nunique(), 1)
        self.assertTrue((panel["Total"] == 116).all())
        self.assertTrue((panel["Sisa"] == 8).all())
        self.assertTrue((panel["stok_habis"] == 0).all())
        self.assertTrue(any("Sheet tersedia" in message for message in messages))
        self.assertFalse(
            any("Could not infer format" in str(item.message) for item in caught_warnings)
        )

    def test_import_drops_invalid_sales_quantities_with_warning(self):
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "invalid-sales.xlsx")
            unduh_template(filepath)
            workbook = load_workbook(filepath)
            worksheet = workbook["Penjualan"]
            worksheet.append(["2026-04-04", "Original", "M", "teks"])
            worksheet.append(["2026-04-04", "Original", "L", 1.5])
            worksheet.append(["2026-04-04", "Original", "XL", -1])
            workbook.save(filepath)

            panel, messages = baca_dan_validasi_excel(filepath)

        self.assertEqual(panel["Tanggal"].nunique(), 1)
        self.assertEqual(panel["Jumlah"].max(), 4)
        self.assertTrue(
            any("3 baris dengan Jumlah bukan bilangan bulat" in message for message in messages)
        )

    def test_import_omits_invalid_production_records(self):
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "invalid-production.xlsx")
            unduh_template(filepath)
            workbook = load_workbook(filepath)
            workbook["Penjualan"].append(["2026-04-04", "Original", "L", 1])
            production_sheet = workbook["Produksi"]
            production_sheet.append(["2026-04-04", 100, 20])
            production_sheet.append(["2026-04-04", "teks", 10])
            production_sheet.append(["2026-04-04", 10, 11])
            production_sheet.append(["2026-04-04", 2.5, 1])
            workbook.save(filepath)

            panel, messages = baca_dan_validasi_excel(filepath)

        valid_production = panel.loc[panel["Tanggal"] == pd.Timestamp("2026-04-03")]
        second_day_production = panel.loc[panel["Tanggal"] == pd.Timestamp("2026-04-04")]
        self.assertTrue((valid_production["Total"] == 116).all())
        self.assertTrue((second_day_production["Total"] == 100).all())
        self.assertTrue((second_day_production["Sisa"] == 20).all())
        self.assertTrue(
            any("3 catatan produksi tidak valid diabaikan" in message for message in messages)
        )

    def test_import_requires_production_record_for_every_sales_date(self):
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "missing-production.xlsx")
            unduh_template(filepath)
            workbook = load_workbook(filepath)
            workbook["Penjualan"].append(["2026-04-04", "Original", "L", 1])
            workbook["Produksi"].append(["2026-04-04", 100, None])
            workbook.save(filepath)

            panel, messages = baca_dan_validasi_excel(filepath)

        self.assertTrue(panel.empty)
        self.assertTrue(
            any(
                "Tanggal tanpa catatan produksi valid: 2026-04-04" in message
                for message in messages
            )
        )

    def test_import_requires_production_sheet(self):
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "missing-production-sheet.xlsx")
            unduh_template(filepath)
            workbook = load_workbook(filepath)
            workbook.remove(workbook["Produksi"])
            workbook.save(filepath)

            panel, messages = baca_dan_validasi_excel(filepath)

        self.assertTrue(panel.empty)
        self.assertTrue(
            any("Sheet 'produksi' wajib diisi" in message for message in messages)
        )

    def test_upload_route_accepts_generated_template(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "template.xlsx")
            active_path = os.path.join(root, "active.parquet")
            unduh_template(filepath)
            with patch.object(app_module, "ACTIVE_DATASET_PATH", active_path), patch.object(
                preprocessing, "ACTIVE_DATASET_PATH", active_path
            ):
                with authenticated_test_client() as client, open(filepath, "rb") as file:
                    response = client.post(
                        "/validasi",
                        data={"file": (file, "template.xlsx")},
                        content_type="multipart/form-data",
                    )

            payload = response.get_json()
            self.assertEqual(response.status_code, 200)
            self.assertTrue(payload["success"])
            self.assertTrue(payload["data_ready"])
            self.assertTrue(os.path.isfile(active_path))
            self.assertIsNone(payload["backup_file"])
            self.assertFalse(os.path.exists(os.path.join(root, "backups")))

    def test_valid_upload_backs_up_previous_active_dataset(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "template.xlsx")
            active_path = os.path.join(root, "active.parquet")
            original = pd.DataFrame(
                [{"Tanggal": pd.Timestamp("2026-06-02"), "Catatan": "sebelumnya"}]
            )
            original.to_parquet(active_path, index=False)
            unduh_template(filepath)

            with patch.object(app_module, "ACTIVE_DATASET_PATH", active_path), patch.object(
                preprocessing, "ACTIVE_DATASET_PATH", active_path
            ):
                with authenticated_test_client() as client, open(filepath, "rb") as file:
                    response = client.post(
                        "/validasi",
                        data={"file": (file, "template.xlsx")},
                        content_type="multipart/form-data",
                    )

            payload = response.get_json()
            backups = os.listdir(os.path.join(root, "backups"))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(backups), 1)
            self.assertEqual(payload["backup_file"], backups[0])
            backup = pd.read_parquet(os.path.join(root, "backups", backups[0]))
            self.assertEqual(backup.to_dict(orient="records"), original.to_dict(orient="records"))
            self.assertNotIn("Catatan", pd.read_parquet(active_path).columns)

    def test_upload_preserves_active_dataset_if_backup_fails(self):
        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "template.xlsx")
            active_path = os.path.join(root, "active.parquet")
            original = pd.DataFrame(
                [{"Tanggal": pd.Timestamp("2026-06-02"), "Catatan": "tetap"}]
            )
            original.to_parquet(active_path, index=False)
            unduh_template(filepath)

            with patch.object(app_module, "ACTIVE_DATASET_PATH", active_path), patch.object(
                preprocessing, "ACTIVE_DATASET_PATH", active_path
            ), patch.object(
                app_module, "backup_active_dataset", side_effect=OSError("disk penuh")
            ):
                with authenticated_test_client() as client, open(filepath, "rb") as file:
                    response = client.post(
                        "/validasi",
                        data={"file": (file, "template.xlsx")},
                        content_type="multipart/form-data",
                    )

            self.assertEqual(response.status_code, 500)
            pd.testing.assert_frame_equal(pd.read_parquet(active_path), original)
            self.assertEqual(sorted(os.listdir(root)), ["active.parquet", "template.xlsx"])

    def test_upload_rejects_file_with_no_valid_sales_rows(self):
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory(prefix="dimsum-excel-test-") as root:
            filepath = os.path.join(root, "invalid-sales.xlsx")
            active_path = os.path.join(root, "active.parquet")
            original = pd.DataFrame(
                [{"Tanggal": pd.Timestamp("2026-06-02"), "Catatan": "tetap"}]
            )
            original.to_parquet(active_path, index=False)
            unduh_template(filepath)
            workbook = load_workbook(filepath)
            workbook["Penjualan"]["D4"] = "bukan angka"
            workbook.save(filepath)

            with patch.object(app_module, "ACTIVE_DATASET_PATH", active_path), patch.object(
                preprocessing, "ACTIVE_DATASET_PATH", active_path
            ):
                with authenticated_test_client() as client, open(filepath, "rb") as file:
                    response = client.post(
                        "/validasi",
                        data={"file": (file, "invalid-sales.xlsx")},
                        content_type="multipart/form-data",
                    )

            payload = response.get_json()
            self.assertEqual(response.status_code, 422)
            self.assertFalse(payload["success"])
            self.assertFalse(payload["data_ready"])
            pd.testing.assert_frame_equal(pd.read_parquet(active_path), original)
            self.assertFalse(os.path.exists(os.path.join(root, "backups")))

    def test_oversized_request_returns_json_error(self):
        with patch.dict(app_module.app.config, {"MAX_CONTENT_LENGTH": 64}):
            with authenticated_test_client() as client:
                response = client.post(
                    "/validasi",
                    data=b"x" * 128,
                    content_type="application/octet-stream",
                )

        self.assertEqual(response.status_code, 413)
        self.assertIn("Permintaan terlalu besar", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
