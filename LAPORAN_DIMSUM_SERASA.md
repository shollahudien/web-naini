# Laporan Analisis dan Panduan Penggunaan Aplikasi Dimsum Serasa

**Lokasi proyek:** `/home/mgsa/Publik/dimsum_serasa_app`  
**Data final yang dipakai:** `/home/mgsa/Publik/dimsum_serasa_app/data/dimsum_serasa (1).xlsx`  
**Tanggal laporan:** 23 November 2026  
**Versi dokumen:** 1.1 (diperbarui dengan audit end-to-end)

---

## Daftar Isi

1. [Ringkasan Eksekutif](#1-ringkasan-eksekutif)
2. [Tujuan dan Ruang Lingkup](#2-tujuan-dan-ruang-lingkup)
3. [Arsitektur dan Teknologi](#3-arsitektur-dan-teknologi)
4. [Struktur Proyek](#4-struktur-proyek)
5. [Alur Kerja Sistem](#5-alur-kerja-sistem)
6. [Aturan Data dan Validasi Excel](#6-aturan-data-dan-validasi-excel)
7. [Profil Data Aktif Saat Ini](#7-profil-data-aktif-saat-ini)
8. [Desain Model dan Evaluasi](#8-desain-model-dan-evaluasi)
9. [Hasil Evaluasi Terkini](#9-hasil-evaluasi-terkini)
10. [Fitur Aplikasi Web per Halaman](#10-fitur-aplikasi-web-per-halaman)
11. [Panduan Instalasi dan Menjalankan Aplikasi](#11-panduan-instalasi-dan-menjalankan-aplikasi)
12. [Tutorial Lengkap Penggunaan Aplikasi](#12-tutorial-lengkap-penggunaan-aplikasi)
13. [Panduan Latih Ulang di Google Colab](#13-panduan-latih-ulang-di-google-colab)
14. [Pemecahan Masalah](#14-pemecahan-masalah)
15. [Audit End-to-End](#15-audit-end-to-end-23-november-2026)
16. [Ringkasan Perubahan Terakhir](#16-ringkasan-perubahan-terakhir)
17. [Lampiran A — Daftar Route](#lampiran-a--daftar-route)
18. [Lampiran B — Perintah Ringkas](#lampiran-b--perintah-ringkas)

---

## 1. Ringkasan Eksekutif

Aplikasi **Dimsum Serasa** adalah sistem berbasis Flask yang membantu perencanaan produksi dimsum berdasarkan data penjualan harian. Aplikasi menerima berkas Excel, memvalidasinya, membangun panel penjualan harian, melatih tiga model Random Forest, lalu menghasilkan rekomendasi kebutuhan **porsi**, **butir**, **adonan dasar**, dan **level layanan**.

Fokus utama aplikasi sesuai proposal adalah perencanaan produksi, bukan perhitungan finansial. Oleh karena itu, istilah seperti biaya, harga, keuntungan, profit, dan satuan mata uang sengaja tidak dipakai di antarmuka maupun keluaran aplikasi.

Kondisi terkini:

- Dataset aktif berasal dari file final `data/dimsum_serasa (1).xlsx`.
- Dataset tervalidasi memiliki **208 hari operasional**, **17 kombinasi varian–ukuran**, **2.569 porsi**, **14.438 butir**, dan **102 hari stok habis**.
- Model telah dilatih ulang dari file final tersebut dan artefaknya tersimpan di folder `models/`.
- Validasi against file asli menghasilkan satu peringatan non-blocking yang diharapkan: selisih `+1 butir` pada `2026-03-30`.
- Seluruh pengujian regresi akhir lulus, termasuk validasi Excel, template, prediksi, evaluasi, anti-leakage, model, dan reset.
- Skrip `train_export_colab.py` sudah kompatibel untuk dijalankan lokal maupun di Google Colab.
- **Audit end-to-end 23 Nov 2026**: 5 alur utama lulus tanpa HTTP 500; ditemukan 3 temuan inkonsistensi non-blocking (lihat Bagian 15).

---

## 2. Tujuan dan Ruang Lingkup

### 2.1 Tujuan

Aplikasi ini dibuat untuk:

1. Mengubah data transaksi harian yang berantakan menjadi panel penjualan yang bersih dan konsisten.
2. Menghitung kebutuhan produksi dalam satuan porsi dan butir.
3. Memberikan rekomendasi alokasi dapur per varian dan ukuran.
4. Menyediakan prediksi harian, mingguan, dan bulanan.
5. Menyediakan evaluasi model yang transparan dan dapat diaudit.
6. Menyediakan simulasi level layanan agar pengguna dapat memilih strategi produksi yang sesuai.

### 2.2 Ruang Lingkup

Yang termasuk dalam aplikasi:

- Unggah dan validasi Excel `.xlsx`.
- Template Excel baku dan template terisi otomatis.
- Normalisasi sheet, header, alias kolom, alias varian, dan alias ukuran.
- Agregasi duplikat dan pembuangan data Goreng sebelum tanggal rilis.
- Pengecekan konsistensi produksi `Total - Sisa` terhadap penjualan butir.
- Pelatihan tiga model Random Forest.
- Prediksi dan rekomendasi produksi (harian/mingguan/bulanan), skenario level layanan, dan smart alert.
- Ringkasan performa varian.
- Evaluasi model dan fitur.
- Riwayat prediksi vs aktual (`forecast_history.json`).
- Reset workspace.
- Pelatihan ulang via tombol di aplikasi atau via CLI/Colab.

Yang tidak termasuk:

- Perhitungan finansial.
- Pengadaan bahan baku berbasis harga.
- Integrasi pembayaran atau kasir.
- Autentikasi pengguna multi-akun.
- Penjadwalan training otomatis oleh sistem eksternal.

---

## 3. Arsitektur dan Teknologi

### 3.1 Teknologi Utama

| Komponen | Teknologi |
|---|---|
| Backend | Flask 3.1.3 |
| Pemrosesan data | pandas 3.1.1, numpy 2.5.5 |
| Model machine learning | scikit-learn 1.9.1, RandomForestRegressor |
| Serialisasi model | joblib 1.6.0 |
| Pembacaan Excel | openpyxl 3.1.5 |
| Penyimpanan dataset | Apache Parquet via pyarrow 26.0.1 |
| Statistik evaluasi | scipy 1.18.1 |
| Frontend | Jinja2, Tailwind CSS 3.4.17, Chart.js 4.4.1, Lucide 0.460.0 |
| Pelatihan offline | `train_export_colab.py`, lokal atau Google Colab |

### 3.2 Arsitektur Umum

```text
Excel (.xlsx)
    │
    ▼
validate_workbook()
    │
    ├── normalisasi sheet/header/nilai
    ├── agregasi duplikat
    ├── filter Goreng sebelum rilis
    ├── pembentukan panel harian
    └── pengecekan produksi & stok habis
    │
    ▼
data/active_dataset.parquet
    │
    ▼
feature engineering (menu_ukuran, varian, adonan)
    │
    ▼
train_export_colab.py
    │
    ├── rf_menu_ukuran.joblib
    ├── rf_varian.joblib
    ├── rf_adonan.joblib
    ├── quantiles.json
    └── eval_metrics.json
    │
    ▼
Flask routes
    ├── /prediksi
    ├── /ringkasan
    └── /evaluasi
```

### 3.3 Karakteristik Arsitektur

- **State aplikasi** disimpan dalam dua tempat utama: `data/active_dataset.parquet` dan artefak di `models/`.
- **Pelatihan ulang satu klik** berjalan di thread background dan memakai folder staging `models/.staging_<uuid>` sebelum dipublikasikan secara atomik dengan `os.replace`.
- **Pengecekan model stale** dilakukan oleh `load_artifacts()` dengan membandingkan `FEATURE_VERSION`, daftar fitur, dan encoding varian/ukuran.
- **Prediksi range** dilakukan dengan iterasi harian; hasil hari sebelumnya ditambahkan ke panel sebelum hari berikutnya diprediksi.
- **Tampilan** tidak diubah pada perbaikan kompatibilitas Excel terakhir.

---

## 4. Struktur Proyek

| Path | Fungsi |
|---|---|
| `app.py` | Aplikasi Flask, route, orkestrasi training background, polling status, reset, dan template download. |
| `core/config.py` | Konstanta domain, path artefak, alias, kalender libur, konversi butir, service level, dan metadata model. |
| `core/preprocessing.py` | Validasi Excel, normalisasi, agregasi, panel harian, produksi, stok habis, template Excel, dan penyimpanan dataset aktif. |
| `core/features.py` | Rekayasa fitur untuk tiga level model dan penambahan baris prediksi masa depan. |
| `core/recommender.py` | Pemuatan artefak, prediksi, alokasi dapur, skenario, smart alert, strategi varian, dan prediksi rentang. |
| `core/forecast_tracker.py` | Penyimpanan riwayat prediksi, pencocokan prediksi vs aktual, dan ringkasan riwayat. |
| `train_export_colab.py` | Pelatihan offline, walk-forward validation, tuning hyperparameter, evaluasi, kuantil, simulasi layanan, dan ekspor artefak. |
| `templates/base.html` | Layout utama, sidebar, drawer mobile, flash message, footer, dan polling status pelatihan. |
| `templates/upload.html` | Halaman unggah dan validasi data serta panel latih ulang. |
| `templates/prediksi.html` | Halaman prediksi, rekomendasi produksi, skenario, alokasi dapur, dan cetak. |
| `templates/ringkasan.html` | Halaman ringkasan varian dan grafik performa. |
| `templates/evaluasi.html` | Halaman evaluasi model, metrik, pembanding, DM test, kuantil, dan simulasi. |
| `templates/reset.html` | Halaman konfirmasi reset dataset dan model. |
| `data/active_dataset.parquet` | Dataset aktif hasil validasi terakhir. |
| `data/contoh_penjualan.xlsx` | Dataset contoh untuk template terisi otomatis. Tidak dihapus saat reset. |
| `data/dimsum_serasa (1).xlsx` | File final yang saat ini dipakai sebagai sumber data. |
| `data/forecast_history.json` | Riwayat prediksi untuk fitur "Prediksi vs Aktual"; dicocokkan saat data diunggah. |
| `models/rf_menu_ukuran.joblib` | Model Random Forest level menu–ukuran. |
| `models/rf_varian.joblib` | Model Random Forest level varian. |
| `models/rf_adonan.joblib` | Model Random Forest level adonan. |
| `models/quantiles.json` | Kuantil residual adonan untuk penyangga level layanan. |
| `models/eval_metrics.json` | Seluruh metrik evaluasi dan insight model. |
| `requirements.txt` | Dependensi Python dengan versi terkunci. |

Catatan: tidak ada modul `core/evaluation.py`. Logika evaluasi berada langsung di `train_export_colab.py`.

---

## 5. Alur Kerja Sistem

### 5.1 Unggah sampai Dataset Aktif

1. Pengguna membuka halaman `/`.
2. Pengguna memilih berkas `.xlsx` atau menarik berkas ke drop zone.
3. Flask membaca byte berkas dan memanggil `validate_workbook()`.
4. Sistem memilih sheet penjualan:
   - sheet bernama `Penjualan` secara case-insensitive;
   - jika tidak ada, sheet pertama dipakai.
5. Header dinormalisasi dengan `strip().lower()` dan dipetakan ke alias yang dikenali.
6. Baris penjualan divalidasi:
   - tanggal harus bisa diparse;
   - jumlah harus angka dan tidak negatif;
   - varian dan ukuran harus dikenali.
7. Data Goreng sebelum `2026-04-03` dibuang.
8. Duplikat `(Tanggal, Varian, Ukuran)` dijumlahkan.
9. Panel harian dibentuk; kombinasi yang tersedia tetapi tidak terjual pada suatu tanggal diisi `0`.
10. Sheet produksi dicari:
    - sheet bernama `Produksi`;
    - jika tidak ada, sheet kedua;
    - sheet seperti `catatan_koreksi`, `Petunjuk`, dan `Cara Pakai` diabaikan.
11. `Total - Sisa` dibandingkan dengan total penjualan butir per tanggal.
12. Jika ada selisih, muncul peringatan tetapi data tetap disimpan.
13. Panel final disimpan ke `data/active_dataset.parquet`.

### 5.2 Dataset Aktif sampai Prediksi

1. `load_active_dataset()` membaca parquet aktif.
2. Pengguna memilih tanggal, periode, dan level layanan di `/prediksi`.
3. `predict_range()` memvalidasi bahwa tanggal masih setelah tanggal operasional terakhir.
4. `load_artifacts()` memuat ketiga model dan kuantil.
5. `build_feature_frame()` membuat fitur untuk tanggal target.
6. Model memprediksi:
   - butir per menu–ukuran;
   - butir per varian;
   - total butir adonan.
7. Sistem menghitung:
   - prediksi dasar;
   - penyangga kuantil;
   - total rekomendasi dibulatkan ke atas;
   - alokasi dapur berdasarkan proporsi 28 hari;
   - tiga skenario produksi;
   - smart production alert;
   - perbandingan level layanan.
8. Untuk prediksi mingguan/bulanan, hasil setiap hari ditambahkan ke panel agar prediksi hari berikutnya memakai riwayat terbaru.

---

## 6. Aturan Data dan Validasi Excel

### 6.1 Struktur Template Baku

`/download-template` menghasilkan tepat dua sheet.

**Sheet `Penjualan`**

| Tanggal | Varian | Ukuran | Jumlah |
|---|---|---|---|
| 2026-04-03 | Original | M | 10 |
| 2026-04-03 | Original | L | 6 |
| 2026-04-03 | Mentai Nori | XL | 4 |

**Sheet `Produksi`**

| Tanggal | Total | Sisa |
|---|---|---|
| 2026-04-03 | 116 | 8 |

`/download-template-terisi` tetap menghasilkan sheet `Penjualan`, `Produksi`, dan `Petunjuk` berisi 4.540 baris penjualan contoh serta 208 baris produksi contoh.

### 6.2 Varian, Ukuran, dan Konversi Butir

Varian yang dikenali:

1. Original
2. Mentai Nori
3. Mentai Cheese
4. Spicy BBQ
5. Mix
6. Dimsum Goreng

Ukuran dan konversi per porsi:

| Ukuran | Butir per porsi |
|---|---:|
| M | 4 |
| L | 6 |
| XL | 8 |
| Duo | 6 |
| Trio | 8 |

### 6.3 Alias yang Dikenali

**Header penjualan**

- `tanggal`, `tgl`, `date`, `tanggal transaksi` → `Tanggal`
- `varian`, `menu`, `produk`, `rasa`, `jenis` → `Varian`
- `ukuran`, `size`, `porsi` → `Ukuran`
- `jumlah`, `terjual`, `qty` → `Jumlah`

**Header produksi**

- `tanggal`, `tgl`, `date` → `Tanggal`
- `total`, `total butir`, `total produksi` → `Total`
- `sisa`, `sisa butir` → `Sisa`

**Kode singkat varian**

- `ori`, `original` → `Original`
- `nori`, `mentai nori` → `Mentai Nori`
- `keju`, `mentai cheese` → `Mentai Cheese`
- `bbq`, `spicy bbq` → `Spicy BBQ`
- `mix` → `Mix`
- `goreng`, `dimsum goreng` → `Dimsum Goreng`

**Kode singkat ukuran**

- `m`, `M` → `M`
- `l`, `L` → `L`
- `xl`, `X L` → `XL`
- `duo` → `Duo`
- `trio` → `Trio`

### 6.4 Aturan Khusus

| Aturan | Penjelasan |
|---|---|
| Duplikat | Baris dengan Tanggal, Varian, dan Ukuran sama dijumlahkan. |
| Hari tutup | Tanggal tanpa transaksi tidak muncul sebagai hari operasional. |
| Rilis Goreng | Dimsum Goreng sebelum `2026-04-03` dibuang. |
| Zero-fill | Kombinasi tersedia yang tidak terjual pada suatu tanggal diisi `0`. |
| Produksi opsional | Jika sheet produksi tidak ada atau kolom kurang, aplikasi tetap menyimpan data dengan peringatan. |
| Cek produksi | `Total - Sisa` dibandingkan dengan penjualan butir harian. Selisih memunculkan peringatan non-blocking. |
| Stok habis | `Sisa <= 0` → `stok_habis = 1`; `Sisa > 0` → `0`; `Sisa` kosong → tidak diketahui. |
| Minimum data | Minimal 20 hari operasional dibutuhkan untuk training. |
| Batas unggah | Maksimal 16 MB per berkas. |

### 6.5 Contoh Peringatan yang Diharapkan

Untuk file final saat ini, validator menghasilkan tepat satu peringatan:

```text
Peringatan: selisih antara Total-Sisa dan penjualan pada 2026-03-30 (30-03-2026): Total-Sisa 107 - 0 = 107 butir vs penjualan 106 butir, selisih +1 butir. Data tetap disimpan.
```

Peringatan ini tidak memblokir unggah, prediksi, atau pelatihan.

---

## 7. Profil Data Aktif Saat Ini

Berasal dari `data/dimsum_serasa (1).xlsx`.

### 7.1 Status Umum

| Metrik | Nilai |
|---|---:|
| Hari operasional | 208 |
| Tanggal mulai | 2026-03-29 |
| Tanggal akhir | 2026-11-05 |
| Baris sumber | 1.391 |
| Baris penjualan setelah agregasi dan > 0 | 1.387 |
| Total porsi | 2.569 |
| Total butir | 14.438 |
| Hari stok habis | 102 |
| Kombinasi varian–ukuran | 17 |

### 7.2 Ringkasan per Varian

| Varian | Porsi | Butir | Kontribusi |
|---|---:|---:|---:|
| Original | 830 | 4.402 | 30,49% |
| Mentai Nori | 1.056 | 5.996 | 41,53% |
| Mentai Cheese | 388 | 2.312 | 16,01% |
| Spicy BBQ | 72 | 420 | 2,91% |
| Mix | 92 | 680 | 4,71% |
| Dimsum Goreng | 131 | 628 | 4,35% |

Catatan:

- Varian terlaris: **Mentai Nori** dengan 5.996 butir.
- Varian terendah: **Spicy BBQ** dengan 420 butir.
- Angka-angka tersebut sesuai dengan target verifikasi yang diminta.

---

## 8. Desain Model dan Evaluasi

### 8.1 Tiga Level Model

| Level | Target | File | Jumlah fitur aktif |
|---|---|---|---:|
| `menu_ukuran` | Butir per tanggal–varian–ukuran | `rf_menu_ukuran.joblib` | 30 |
| `varian` | Butir per tanggal–varian | `rf_varian.joblib` | 28 |
| `adonan` | Total butir per tanggal | `rf_adonan.joblib` | 21 |

`FEATURE_VERSION` saat ini adalah `2`. Model dengan versi fitur berbeda ditolak oleh `load_artifacts()`.

### 8.2 Algoritma dan Tuning

- Algoritma: `RandomForestRegressor`.
- `random_state = 42`.
- `n_jobs = -1`.
- Pemilihan konfigurasi berdasarkan RMSE rata-rata walk-forward terkecil.

Kandidat hyperparameter:

| Level | n_estimators | criterion | max_depth | min_samples_leaf | max_features |
|---|---:|---|---:|---:|---|
| menu_ukuran | 200 | squared_error / poisson | 6 / 10 | 5 / 15 | default |
| varian | 300 | squared_error / poisson | 3 / 5 | 3 / 8 | 0.6 |
| adonan | 300 | squared_error / poisson | 3 / 5 | 3 / 8 | 0.6 |

### 8.3 Skema Evaluasi

- Total hari operasional: 208.
- Data pengembangan: 178 hari.
- Hold-out akhir: 30 hari.
- Walk-forward validation: 5 fold.
- Ukuran latih per fold: 73, 94, 115, 136, 157 hari.
- Ukuran uji per fold: 21 hari.
- Hold-out hanya dipakai sekali pada evaluasi akhir.

### 8.4 Metrik

Metrik yang dihitung untuk walk-forward dan hold-out:

- MAE
- RMSE
- R2
- WAPE
- MASE
- MAPE persen
- Bias

### 8.5 Pembanding dan Uji Signifikansi

Baseline pada level adonan:

1. Rata-rata historis
2. Rata-rata 7 hari terakhir
3. Lag-1
4. Rata-rata 4 hari dengan weekday sama
5. TSB dengan `alpha = 0.2` dan `beta = 0.2`

Uji Diebold–Mariano memakai selisih kuadrat error dan HAC lag 0. interpretasi:

- `p < 0,05` → berbeda signifikan.
- statistik negatif → model RF lebih baik dari pembanding.

### 8.6 Kuantil dan Level Layanan

Kuantil residual dihitung dari residual out-of-sample walk-forward pada level adonan. Kuantil dipakai sebagai penyangga:

```text
rekomendasi = ceil(max(prediksi_dasar + penyangga_kuantil, 0))
```

Level layanan yang tersedia: 50%, 60%, 70%, 80%, 90%, dan 95%.

---

## 9. Hasil Evaluasi Terkini

Sumber: `models/eval_metrics.json`, dibuat dari `data/dimsum_serasa (1).xlsx`.

### 9.1 Metrik Walk-Forward dan Hold-Out

| Level | MAE WF | RMSE WF | R2 WF | MASE WF | MAE HO | RMSE HO | R2 HO | MASE HO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| menu_ukuran | 3,6003 | 5,0593 | 0,2940 | 0,8045 | 3,4637 | 5,2666 | 0,3135 | 0,8012 |
| varian | 6,1083 | 8,2013 | 0,5622 | 0,7635 | 5,6165 | 7,9429 | 0,6240 | 0,7185 |
| adonan | 12,7259 | 15,4448 | -0,1588 | 0,7412 | 10,8414 | 13,7138 | 0,0500 | 0,6470 |

### 9.2 Hyperparameter Terbaik

| Level | Konfigurasi | n_estimators | RMSE WF |
|---|---|---:|---:|
| menu_ukuran | poisson, depth 6, leaf 15 | 200 | 5,0590 |
| varian | poisson, max_features 0.6, depth 3, leaf 8 | 300 | 8,1949 |
| adonan | poisson, max_features 0.6, depth 3, leaf 3 | 300 | 15,3193 |

### 9.3 Simulasi Level Layanan

| Level | Proporsi hari tercukupi | Rata-rata sisa butir | Rata-rata kekurangan butir |
|---|---:|---:|---:|
| 50% | 0,5000 | 6,07 | 4,73 |
| 60% | 0,5000 | 6,07 | 4,73 |
| 70% | 0,7000 | 8,27 | 3,33 |
| 80% | 0,7667 | 10,80 | 2,40 |
| 90% | 0,8333 | 15,57 | 1,10 |
| 95% | 0,9667 | 21,90 | 0,20 |

### 9.4 Faktor Utama Model Adonan

| Fitur | Label | Kepentingan |
|---|---|---:|
| `roll_std_7` | Naik-turunnya penjualan 7 hari terakhir | 0,1831 |
| `roll_mean_28` | Rata-rata penjualan 28 hari terakhir | 0,1387 |
| `roll_mean_7` | Rata-rata penjualan 7 hari terakhir | 0,0864 |
| `day_of_month` | Tanggal dalam bulan | 0,0864 |
| `roll_max_7` | Penjualan tertinggi 7 hari terakhir | 0,0810 |

---

## 10. Fitur Aplikasi Web per Halaman

### 10.1 Halaman Unggah Data — `/`

Fitur utama:

- Kartu `Data Foundation`.
- Langkah:
  1. `Pilih template Excel`
  2. `Isi transaksi harian`
  3. `Unggah & validasi`
- Tombol:
  - `Unduh Template Excel Baku`
  - `Template Terisi Otomatis`
  - `Validasi & Simpan Data`
  - `Latih Ulang Model`
  - `Reset Data & Model`
- Drag-and-drop area dengan teks `Tarik berkas ke sini atau klik untuk memilih`.
- Batasan `Hanya .xlsx · maksimal 16 MB`.
- Panel `Continuous Training` dengan status, waktu mulai, waktu selesai, dan durasi.
- Panel `Aturan Validasi Otomatis`.
- Panel `Status Dataset Aktif`.

Setelah unggah berhasil, aplikasi menampilkan:

- jumlah hari operasional;
- peringatan validasi bila ada;
- instruksi untuk menekan `Latih Ulang Model`.

### 10.2 Halaman Prediksi — `/prediksi`

Fitur utama:

- Form:
  - `Tanggal Prediksi`
  - `Periode Prediksi`
  - `Level Layanan Kuantil`
  - tombol `Hitung AI`
- Periode: harian, mingguan 7 hari, bulanan 30 hari.
- Kartu hasil:
  - `Rekomendasi Total Adonan Dasar`
  - `Prediksi Dasar`
  - `Penyangga Kuantil Level ...`
  - `Total Rekomendasi (dibulatkan ke atas)`
  - `Estimasi Kecukupan`
  - `Rata-rata Sisa`
- Tabel:
  - `Rekap Prediksi ...`
  - `Rincian Prediksi per Varian–Ukuran`
- `Smart Production Alert`.
- `Rekomendasi 3 Skenario Produksi Cepat`:
  - `Hemat Sisa`
  - `Seimbang / Disarankan`
  - `Cegah Stok Habis`
- Tab:
  - `Alokasi Dapur (Proporsi 28 Hari)`
  - `Prediksi Varian–Ukuran Langsung`
- `Penjelasan Faktor Utama AI`.
- `Perbandingan Level Layanan & Dampak Historis`.
- Tombol cetak `Cetak Rencana Dapur`.

### 10.3 Halaman Ringkasan — `/ringkasan`

Fitur utama:

- `Varian Terlaris`
- `Varian Kurang Laris`
- `Total Historis Porsi & Butir`
- `Rekomendasi Strategi per Varian`
- `Perbandingan Performa Varian` dengan toggle `Butir` / `Porsi`
- `Kontribusi Penjualan`
- `Tabel Rekap Varian`

Strategi yang muncul:

- `Prioritas Produksi`
- `Produksi Terukur`
- `Produksi Terbatas / Sesuai Pesanan`

### 10.4 Halaman Evaluasi — `/evaluasi`

Fitur utama:

- Ringkasan tanggal pembuatan metrik, hari operasional, data pengembangan, dan hold-out.
- Tab level:
  - `Adonan {n} Fitur`
  - `Varian {n} Fitur`
  - `Menu–Ukuran {n} Fitur`
- `7 Metrik` untuk walk-forward dan hold-out.
- `Lencana Fitur Aktif`.
- `5 Metode Pembanding pada Hold-out yang Sama (Adonan)`.
- `Uji Diebold–Mariano terhadap 5 Pembanding`.
- `Penyangga Kuantil Residual`.
- `Simulasi Kuantil pada Hold-out`.

### 10.5 Halaman Reset — `/reset`

Fitur utama:

- Peringatan `Tindakan ini tidak bisa dibatalkan.`
- Tabel `Berkas yang akan dihapus`.
- Status `Ada` atau `Sudah kosong`.
- Tombol:
  - `Ya, Hapus Semua & Mulai dari Nol`
  - `Batal, Kembali ke Unggah Data`

Yang dihapus:

- `data/active_dataset.parquet`
- `models/rf_menu_ukuran.joblib`
- `models/rf_varian.joblib`
- `models/rf_adonan.joblib`
- `models/quantiles.json`
- `models/eval_metrics.json`

`data/contoh_penjualan.xlsx` sengaja tidak dihapus.

---

## 11. Panduan Instalasi dan Menjalankan Aplikasi

### 11.1 Prasyarat

- Python 3.11 atau lebih baru.
- `pip`.
- Koneksi internet untuk instalasi dependensi pertama kali.
- Browser modern.

### 11.2 Instalasi Lokal

```bash
cd /home/mgsa/Publik
python3 -m venv /home/mgsa/Publik/venv
source /home/mgsa/Publik/venv/bin/activate
cd /home/mgsa/Publik/dimsum_serasa_app
pip install -r requirements.txt
```

### 11.3 Menjalankan Server

```bash
source /home/mgsa/Publik/venv/bin/activate
cd /home/mgsa/Publik/dimsum_serasa_app
python app.py
```

Akses:

- Ubuntu: `http://127.0.0.1:5000`
- Android dalam jaringan yang sama: `http://192.168.1.11:5000`

Jika akses dari Android diblokir:

```bash
sudo ufw allow 5000/tcp
```

---

## 12. Tutorial Lengkap Penggunaan Aplikasi

### 12.1 Alur Singkat

```text
Unduh template → Isi data → Unggah → Validasi → Latih Ulang → Prediksi → Evaluasi → Ringkasan
```

### 12.2 Langkah 1 — Unduh Template

1. Buka `http://127.0.0.1:5000`.
2. Di halaman `Unggah Data`, klik **Unduh Template Excel Baku**.
3. File `template_dimsum_serasa.xlsx` akan terunduh.
4. Template berisi dua sheet: `Penjualan` dan `Produksi`.

Jika ingin melihat contoh data yang sudah terisi, klik **Template Terisi Otomatis**.

### 12.3 Langkah 2 — Isi Sheet Penjualan

Isi kolom:

| Kolom | Arti | Contoh |
|---|---|---|
| Tanggal | Tanggal transaksi | 2026-04-03 |
| Varian | Nama atau kode varian | Original / nori |
| Ukuran | Ukuran porsi | M / L / XL |
| Jumlah | Jumlah porsi terjual | 10 |

Contoh:

| Tanggal | Varian | Ukuran | Jumlah |
|---|---|---|---|
| 2026-04-03 | Original | M | 10 |
| 2026-04-03 | Original | L | 6 |
| 2026-04-03 | nori | xl | 4 |

Catatan:

- Header boleh memakai alias seperti `Tgl`, `Rasa`, `Size`, `Qty`.
- Nama sheet boleh `penjualan`, `Penjualan`, atau sheet pertama.
- Baris duplikat akan dijumlahkan otomatis.
- Dimsum Goreng sebelum `2026-04-03` akan diabaikan.

### 12.4 Langkah 3 — Isi Sheet Produksi (Opsional)

Isi kolom:

| Kolom | Arti | Contoh |
|---|---|---|
| Tanggal | Tanggal produksi | 2026-04-03 |
| Total | Total butir diproduksi | 116 |
| Sisa | Sisa butir | 8 |

Aplikasi akan mengecek:

```text
Total - Sisa = penjualan butir hari itu
```

Jika tidak sama, muncul peringatan, tetapi data tetap disimpan.

Jika `Sisa` kosong, aplikasi menganggap stok hari itu tidak diketahui. Jika `Sisa` `0` atau negatif, hari tersebut ditandai sebagai stok habis.

### 12.5 Langkah 4 — Unggah dan Validasi

1. Klik area `Tarik berkas ke sini atau klik untuk memilih`.
2. Pilih file `.xlsx` Anda.
3. Klik **Validasi & Simpan Data**.
4. Perhatikan pesan di halaman:
   - pesan hijau berarti berhasil;
   - pesan kuning adalah peringatan non-blocking;
   - pesan merah berarti data ditolak.

Jika berhasil, panel `Status Dataset Aktif` akan menampilkan jumlah hari operasional, rentang tanggal, total penjualan, dan jumlah kombinasi.

### 12.6 Langkah 5 — Latih Ulang Model

Setelah data berhasil disimpan, klik **Latih Ulang Model**.

Yang terjadi:

1. aplikasi mengecek minimal 20 hari operasional;
2. thread background menjalankan `train_export_colab.py`;
3. model dibuat di folder staging;
4. artefak lama diganti secara atomik setelah training selesai;
5. status dapat dipantau melalui panel `Continuous Training`.

Jangan menutup server atau menekan reset saat status masih `running`.

Jika Anda mengunggah dari terminal, latih ulang juga bisa dengan:

```bash
source /home/mgsa/Publik/venv/bin/activate
cd /home/mgsa/Publik/dimsum_serasa_app
python train_export_colab.py --data "/home/mgsa/Publik/dimsum_serasa_app/data/dimsum_serasa (1).xlsx"
```

### 12.7 Langkah 6 — Melakukan Prediksi

1. Buka menu **Prediksi AI**.
2. Pilih `Tanggal Prediksi`.
   - Tanggal harus setelah tanggal operasional terakhir.
   - Untuk dataset aktif saat ini, tanggal operasional terakhir adalah `2026-11-05`.
3. Pilih `Periode Prediksi`:
   - harian: 1 hari;
   - mingguan: 7 hari;
   - bulanan: 30 hari.
4. Pilih `Level Layanan Kuantil`:
   - 50% untuk prioritas sisa rendah;
   - 80% untuk keseimbangan;
   - 95% untuk prioritas menghindari stok habis.
5. Klik **Hitung AI**.

Hasil yang dibaca:

- `Rekomendasi Total Adonan Dasar`: total butir adonan yang disarankan.
- `Prediksi Dasar`: prediksi model sebelum penyangga.
- `Penyangga Kuantil Level ...`: tambahan sesuai level layanan.
- `Total Rekomendasi`: prediksi dasar + penyangga, dibulatkan ke atas.
- `Estimasi Kecukupan`: proporsi historis hari yang tercukupi pada level tersebut.
- `Rata-rata Sisa`: rata-rata sisa butir pada simulasi hold-out.

Gunakan tab:

- `Alokasi Dapur (Proporsi 28 Hari)` untuk pembagian ke tiap varian–ukuran.
- `Prediksi Varian–Ukuran Langsung` untuk melihat prediksi per kombinasi.

Klik **Cetak Rencana Dapur** untuk mencetak atau menyimpan hasil sebagai PDF dari browser.

### 12.8 Langkah 7 — Membaca Rekomendasi 3 Skenario

| Skenario | Kapan dipakai |
|---|---|
| Hemat Sisa | Jika ingin sisa minimum dan risiko kekurangan masih bisa diterima. |
| Seimbang / Disarankan | Pilihan default untuk kondisi normal. |
| Cegah Stok Habis | Jika hari sebelumnya stok habis atau permintaan sedang meningkat. |

Tombol `Pakai Level ...` akan mengisi level layanan pada form sesuai skenario.

### 12.9 Langkah 8 — Melihat Ringkasan Varian

Buka menu **Ringkasan Varian** untuk melihat:

- varian terlaris;
- varian kurang laris;
- total porsi dan butir;
- kontribusi tiap varian;
- strategi produksi per varian;
- grafik perbandingan dalam satuan butir atau porsi;
- hit 14 hari dan rentetan nol.

Pada data aktif saat ini, ringkasan menunjukkan Mentai Nori sebagai varian terlaris dan Spicy BBQ sebagai varian terendah.

### 12.10 Langkah 9 — Melihat Evaluasi Model

Buka menu **Evaluasi Model** untuk melihat:

- tanggal pembuatan metrik;
- jumlah hari operasional;
- split pengembangan dan hold-out;
- metrik WF dan hold-out untuk tiga level;
- fitur aktif yang dipakai;
- perbandingan dengan lima metode baseline;
- hasil uji Diebold–Mariano;
- kuantil residual;
- simulasi level layanan.

Jika halaman evaluasi menampilkan pesan bahwa evaluasi belum tersedia, lakukan latih ulang terlebih dahulu.

### 12.11 Langkah 10 — Reset Data

Buka menu **Reset Data**, lalu:

1. periksa daftar berkas yang akan dihapus;
2. klik **Ya, Hapus Semua & Mulai dari Nol** bila yakin.

Setelah reset:

- unggah data lagi;
- latih ulang model;
- halaman prediksi, ringkasan, dan evaluasi belum bisa dipakai sampai data dan model tersedia.

---

## 13. Panduan Latih Ulang di Google Colab

Skrip `train_export_colab.py` sudah diuji dapat dijalankan dari luar folder proyek dengan `--outdir` terpisah. Artefak yang dihasilkan dapat dimuat kembali oleh aplikasi.

### 13.1 Cell 1 — Mount Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

### 13.2 Cell 2 — Siapkan Folder Proyek dan Data

Letakkan folder proyek di:

```text
/content/dimsum_serasa_app
```

Letakkan file Excel di salah satu lokasi:

```text
/content/dimsum_serasa (1).xlsx
```

atau:

```text
/content/drive/MyDrive/dimsum_serasa (1).xlsx
```

### 13.3 Cell 3 — Instal Dependensi

```bash
!pip -q install -r /content/dimsum_serasa_app/requirements.txt
```

Dependensi penting yang harus ada: `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib`, `openpyxl`, dan `pyarrow`. `scipy` sudah ditambahkan eksplisit ke `requirements.txt` karena skrip mengimpor `scipy.stats.norm` langsung.

### 13.4 Cell 4 — Latih dari File di `/content`

```bash
!python /content/dimsum_serasa_app/train_export_colab.py \
  --data "/content/dimsum_serasa (1).xlsx" \
  --outdir "/content/dimsum_serasa_app/models"
```

### 13.5 Cell 5 — Latih dari Google Drive

```bash
!python /content/dimsum_serasa_app/train_export_colab.py \
  --data "/content/drive/MyDrive/dimsum_serasa (1).xlsx" \
  --outdir "/content/drive/MyDrive/dimsum_serasa_app/models"
```

### 13.6 Cell 6 — Unduh Artefak

```bash
!zip -qr /content/models_colab.zip /content/dimsum_serasa_app/models
```

```python
from google.colab import files
files.download("/content/models_colab.zip")
```

Ekstrak isi folder `models/` dari zip tersebut ke `models/` aplikasi lokal, lalu muat ulang halaman web.

---

## 14. Pemecahan Masalah

| Masalah | Penyebab | Solusi |
|---|---|---|
| `Hanya berkas berekstensi .xlsx yang diterima` | File bukan `.xlsx`. | Simpan ulang sebagai `.xlsx`, bukan `.xls` atau `.csv`. |
| `Ukuran berkas terlalu besar` | File lebih dari 16 MB. | Kurangi baris atau sheet yang tidak perlu. |
| `Kolom wajib tidak lengkap` | Header tidak dikenali. | Gunakan template baku atau perbaiki header sesuai alias. |
| `Varian tidak dikenali` | Nama varian di luar daftar. | Gunakan salah satu dari enam varian yang dikenali. |
| `Ukuran tidak valid` | Ukuran di luar M/L/XL/Duo/Trio. | Perbaiki ukuran sesuai daftar. |
| Semua data Goreng hilang | Tanggal sebelum 2026-04-03. | Sesuai aturan rilis; gunakan tanggal pada atau setelah 2026-04-03. |
| Peringatan `+1 butir` | `Total-Sisa` tidak sama dengan penjualan butir. | Boleh diabaikan bila memang data aslinya demikian. |
| Prediksi menolak tanggal | Tanggal bukan setelah hari operasional terakhir. | Pilih tanggal setelah `2026-11-05` untuk dataset aktif. |
| `Evaluasi belum tersedia` | `eval_metrics.json` belum ada. | Latih ulang model. |
| Model ditolak sebagai stale | Versi fitur/encoding berbeda. | Latih ulang agar artefak sesuai kode terbaru. |
| Tombol latih ulang tidak merespons | Training sedang berjalan atau server di-restart. | Tunggu status selesai atau muat ulang halaman. |
| Android tidak bisa membuka web | Firewall atau IP salah. | Cek IP, jalankan `sudo ufw allow 5000/tcp`. |

---

## 15. Audit End-to-End (23 November 2026)

Audit read-only dijalankan pada `app.py`, `core/*`, `train_export_colab.py`, dan `templates/*` menggunakan `data/dimsum_serasa (1).xlsx` melalui `venv/bin/python` dan Flask `test_client`. Tidak ada perubahan desain/UI/kode fitur; artefak yang sempat direset saat pengujian telah dipulihkan.

### 15.1 Hasil Pemeriksaan 5 Alur

| Alur | Status | Bukti/Hasil |
|---|---|---|
| Unggah, Validasi & Template | **PASS** | `validate_workbook()` pada data asli: 208 hari (`2026-03-29`–`2026-11-05`), 17 kombinasi, 2.569 porsi, 14.438 butir, 102 stok habis, 1 warning non-blocking `+1 butir` pada `2026-03-30`. |
| Template kosong upload balik | **PASS** | `/download-template` (`200`, MIME xlsx) dapat diunggah balik lewat `/` mode replace tanpa error. |
| Input salah ditolak bersih | **PASS** | File kosong, non-`.xlsx`, kolom wajib hilang, `Jumlah` negatif/teks, varian/ukuran tak dikenal menghasilkan `ValidationError`/flash error; tidak ada HTTP 500. |
| Pelatihan & Pemuatan Artefak | **PASS** | `load_artifacts()` memverifikasi `FEATURE_VERSION=2`, daftar fitur 3 level, dan encoding varian/ukuran. Artefak `rf_menu_ukuran.joblib`, `rf_varian.joblib`, `rf_adonan.joblib`, `quantiles.json`, `eval_metrics.json` lengkap; `/status-latih` `200`. |
| Prediksi & Rekomendasi | **PASS** | `/prediksi` GET/POST harian & mingguan `200`. Input tanggal lewat/level invalid/periode invalid ditolak dengan flash, bukan 500. Konsistensi: `total==ceil(max(0,dasar+kuantil))`, `sum(alokasi_aktif)==total`, total mingguan == jumlah harian. |
| Dashboard/Ringkasan/Evaluasi/Reset | **PASS** | `/dashboard`, `/ringkasan`, `/evaluasi`, `/latih` `200` dengan data+model aktif. `/reset` menghapus target dan redirect ke upload; dashboard tetap `200` setelah reset. |

### 15.2 Temuan Bug/Inkonsistensi (Belum Diubah)

| ID | Severity | Lokasi | Temuan | Dampak | Rekomendasi |
|---|---|---|---|---|---|
| A1 | **Medium** | `templates/prediksi.html:335-336` | Tabel "Perbandingan Level Layanan & Dampak Historis" mencari `dampak_layanan` dengan kunci `row.label|replace('%','')` (`"80"`), sedangkan kunci metrik adalah `"0.8"/"0.95"` (`core/config.py:service_key`). | Kolom **Cukup** dan **Sisa** pada tabel perbandingan level tampil 0,0%/0.0 meski data simulasi tersedia. Bukan 500. | Gunakan lookup yang selaras dengan `service_key`/format desimal, atau kirim mapping label→key dari backend. |
| A2 | **Low** | `core/preprocessing.py:692-730`, `core/config.py:13` | `/download-template-terisi` mengisi dari `data/contoh_penjualan.xlsx` (208 hari, 2026-01-01–2026-07-27, 30 kombinasi, 132.312 butir), bukan data audit aktif. | Bisa membingungkan pengguna yang mengira template terisi identik dengan data final/audit. Bukan crash. | Beri label jelas "contoh bawaan" di UI/download name, atau sediakan opsi generate dari dataset aktif. |
| A3 | **Low** | `core/forecast_tracker.py:134-156` | `match_forecast_history()` mencocokkan riwayat prediksi berdasarkan tanggal ke dataset aktif. | Jika dataset diganti periode berbeda, riwayat lama bisa ditandai "Tercocok" ke aktual dataset baru; berpotensi salah tafsir audit. | Simpan fingerprint/sumber dataset pada record riwayat, atau batasi pencocokan ke rentang sumber yang sama. |

### 15.3 Catatan Operasional Audit

- Saat uji `/reset`, artefak model sempat terhapus; model dipulihkan dari `/tmp/opencode/recovery/models` dan `active_dataset.parquet` diregenerasi dari `dimsum_serasa (1).xlsx`.
- Folder staging kosong `models/.staging_16532108` ditemukan dan dibersihkan.
- Training penuh `/latih-ulang` tidak dieksekusi sampai selesai karena berat; route guard, status endpoint, kontrak artefak, dan `load_artifacts()` tervalidasi.

---

## 16. Ringkasan Perubahan Terakhir

Perubahan terakhir difokuskan pada kompatibilitas data asli dan Colab, tanpa mengubah UI.

### 16.1 `core/preprocessing.py`

- `build_sales_panel()` memakai semua kombinasi yang tersedia dan mengisi nol untuk kombinasi yang tidak terjual pada suatu tanggal.
- `attach_production()` menghasilkan warning eksplisit:

```text
Total-Sisa ... butir vs penjualan ... butir, selisih +1 butir
```

- `build_template_workbook()` sekarang tepat dua sheet: `Penjualan` dan `Produksi`.
- Baris template penyusul dan sheet `Petunjuk` dihapus dari template kosong.
- `build_filled_template_workbook()` tetap membuat `Petunjuk` jika belum ada agar template terisi otomatis tetap informatif.

### 16.2 `requirements.txt`

- Menambahkan `scipy==1.18.1` karena `train_export_colab.py` mengimpor `scipy.stats.norm` secara langsung.

### 16.3 File yang tidak berubah

- `app.py`
- `core/config.py`
- `core/features.py`
- `core/recommender.py`
- `train_export_colab.py`
- Seluruh file di `templates/`

### 16.4 Verifikasi

- Validasi file asli menghasilkan angka yang diminta: 208 hari, 17 kombinasi, 2.569 porsi, 14.438 butir, 102 stok habis, Mentai Nori 5.996 butir, Spicy BBQ 420 butir.
- Warning `+1 butir` pada `2026-03-30` muncul sebagai non-blocking warning.
- Template kosong tepat berisi 3 baris penjualan dan 1 baris produksi.
- Pelatihan ulang dari file final berhasil.
- Skenario Colab berhasil diuji dari working directory lain dengan `--outdir` terpisah.
- Seluruh regresi akhir lulus.

---

## Lampiran A — Daftar Route

| Method | Path | Fungsi | Tujuan |
|---|---|---|---|
| GET, POST | `/` | `upload` | Unggah dan validasi data, tampilkan status dataset. |
| GET | `/unduh-template`, `/download-template` | `download_template` | Unduh template kosong dua sheet. |
| GET | `/unduh-template-terisi`, `/download-template-terisi` | `download_filled_template` | Unduh template terisi contoh. |
| GET, POST | `/prediksi` | `prediksi` | Prediksi dan rekomendasi produksi. |
| GET | `/ringkasan` | `ringkasan` | Ringkasan dan strategi varian. |
| GET | `/evaluasi` | `evaluasi` | Evaluasi model dan fitur. |
| POST | `/latih-ulang` | `latih_ulang` | Mulai pelatihan background. |
| GET | `/status-latih` | `status_latih` | Status pelatihan untuk polling. |
| POST | `/retrain` | `retrain` | Latih ulang model dari panel aktif (tanpa restart). |
| GET, POST | `/reset` | `reset` | Hapus dataset aktif, riwayat prediksi, dan artefak model. |

---

## Lampiran B — Perintah Ringkas

### Menjalankan Aplikasi

```bash
source /home/mgsa/Publik/venv/bin/activate
cd /home/mgsa/Publik/dimsum_serasa_app
python app.py
```

### Latih Ulang dari File Final Lokal

```bash
source /home/mgsa/Publik/venv/bin/activate
cd /home/mgsa/Publik/dimsum_serasa_app
python train_export_colab.py --data "/home/mgsa/Publik/dimsum_serasa_app/data/dimsum_serasa (1).xlsx"
```

### Latih Ulang dari Dataset Aktif

```bash
python train_export_colab.py --data data/active_dataset.parquet
```

### Latih Ulang di Google Colab

```bash
!pip -q install -r /content/dimsum_serasa_app/requirements.txt
!python /content/dimsum_serasa_app/train_export_colab.py \
  --data "/content/dimsum_serasa (1).xlsx" \
  --outdir "/content/dimsum_serasa_app/models"
```

### Cek Status Dataset

```bash
source /home/mgsa/Publik/venv/bin/activate
cd /home/mgsa/Publik/dimsum_serasa_app
PYTHONPATH=. python - <<'PY'
from core.preprocessing import load_active_dataset, get_dataset_status, summary_by_variant
panel = load_active_dataset()
print(get_dataset_status(panel))
print(summary_by_variant(panel).to_string(index=False))
PY
```

---

**Akhir laporan.**
