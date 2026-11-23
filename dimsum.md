Bertindaklah sebagai Senior Python, Flask, dan Machine Learning Engineer.

Tugasmu adalah membangun secara lengkap aplikasi web **Sistem Prediksi Penjualan per Varian dan Ukuran Dimsum dengan Random Forest Regression untuk Perencanaan Produksi UMKM Dimsum Serasa** menggunakan **Python dan Flask**.

Fokus sepenuhnya pada pembangunan aplikasi yang siap dijalankan dan sesuai spesifikasi di bawah ini. **Jangan membuat skrip pengujian Black Box maupun kuesioner UAT pada tahap ini.**

---

## 1. Konteks & Batasan Sistem
- **Tujuan Aplikasi**: Membantu pemilik UMKM Dimsum Serasa memprediksi penjualan **1 hari operasional ke depan** pada tiga tingkat (kombinasi varian–ukuran, varian, dan adonan dasar) serta menerjemahkannya menjadi rekomendasi jumlah produksi adonan dasar berbasis kuantil residual.
- **Prinsip Arsitektur**:
  1. Pisahkan proses pelatihan model (dijalankan *offline* di Google Colab / skrip terpisah lalu diekspor ke folder `models/`) dari proses inferensi di aplikasi web Flask agar aplikasi ringan dan cepat.
  2. Gunakan **modul prapemrosesan dan rekayasa fitur bersama (`core/preprocessing.py` dan `core/features.py`)** yang identik saat pelatihan dan saat prediksi di Flask untuk menjamin konsistensi fitur dan mencegah kebocoran data (*data leakage*).
- **Batasan Ruang Lingkup**:
  - Tidak membahas prediksi pendapatan, keuntungan, biaya produksi, atau manajemen persediaan menyeluruh.
  - Tidak menggantikan pencatatan transaksi (POS).
  - Rekomendasi produksi bersifat **bahan pertimbangan** (bukan keputusan otomatis), dan penjualan pada hari stok habis diperlakukan sebagai batas bawah permintaan (*censored demand*).

---

## 2. Tech Stack & Struktur Direktori Wajib
Gunakan **Python 3.10+**, **Flask**, `pandas`, `numpy`, `scikit-learn`, `joblib`, `openpyxl`, `pyarrow`, serta antarmuka **HTML5 + Jinja2 + Bootstrap 5** (opsional: Chart.js untuk grafik ringkasan varian).

Buat struktur proyek persis seperti berikut:

```text
dimsum_serasa_app/
├── app.py                     # Aplikasi utama & seluruh route Flask
├── train_export_colab.py      # Skrip pelatihan 3 model RF, evaluasi & ekspor ke models/
├── requirements.txt           # Daftar dependensi dengan versi terkunci
├── core/
│   ├── __init__.py
│   ├── config.py              # Konstanta konversi butir, varian, level layanan, libur 2026
│   ├── preprocessing.py       # Validasi Excel, agregasi duplikat, panel harian, cek produksi
│   ├── features.py            # Rekayasa fitur 3 tingkat (shift anti-leakage) & proporsi 28 hari
│   └── recommender.py         # Inferensi 3 tingkat + rumus rekomendasi kuantil
├── models/                    # Artefak hasil pelatihan
│   ├── rf_menu_ukuran.joblib
│   ├── rf_varian.joblib
│   ├── rf_adonan.joblib
│   ├── quantiles.json
│   └── eval_metrics.json
├── data/
│   └── active_dataset.parquet # Cache dataset valid dari unggahan Excel terakhir
└── templates/
    ├── base.html
    ├── upload.html
    ├── prediksi.html
    ├── ringkasan.html
    └── evaluasi.html


3. Aturan Bisnis & Validasi Data Excel (core/config.py & core/preprocessing.py)
Produk & Konversi Satuan:
6 Varian: Original, Mentai Nori, Mentai Cheese, Spicy BBQ, Mix, Dimsum Goreng.
5 Ukuran & Konversi Butir per Porsi: M = 4, L = 6, XL = 8, Duo = 6, Trio = 8.
Seluruh varian (kukus maupun goreng) berasal dari satu adonan dasar Original.
Validasi Sheet 1 (Rekap Penjualan):
Hanya menerima file berformat .xlsx. Tolak jika file kosong atau bukan .xlsx.
Kolom wajib: Tanggal, Varian, Ukuran, Jumlah (dalam satuan porsi). Tolak dan sebutkan kolom yang hilang jika tidak lengkap.
Validasi setiap baris: tolak jika terdapat tanggal kosong/tidak valid, atau Jumlah kosong, bukan angka, atau bernilai negatif (< 0), atau Ukuran di luar daftar konversi.
Jumlahkan baris duplikat pada kombinasi (Tanggal, Varian, Ukuran) yang sama.
Pembentukan Panel Hari Operasional:
Hari operasional adalah tanggal yang memiliki catatan penjualan; hari toko tutup (tanpa catatan) dikeluarkan dari data.
Varian Dimsum Goreng hanya dibentuk mulai tanggal rilis 2026-04-03 (sebelum tanggal tersebut dikeluarkan dari panel, bukan diisi nol).
Kombinasi varian–ukuran lain yang tersedia pada hari operasional namun tidak terjual diisi nilai 0 (produk tersedia tetapi tidak terjual).
Hitung kolom butir = Jumlah * pcs_per_porsi.
Validasi Sheet 2 (Catatan Produksi — Opsional):
Kolom: Tanggal, Total (jumlah diproduksi dalam butir), Sisa (jumlah tidak terjual dalam butir).
Lakukan pengecekan konsistensi: Total - Sisa dibandingkan dengan total penjualan harian dalam butir. Jika ada hari yang selisih, tampilkan peringatan (warning) yang jelas tanpa memblokir proses unggah.
Tandai stok_habis = 1 jika Sisa <= 0. Jika Sisa kosong (NaN), anggap tidak diketahui (bukan nol dan bukan stok habis).
4. Rekayasa Fitur 3 Tingkat (core/features.py)
Pastikan seluruh fitur historis menggunakan pergeseran minimal 1 hari operasional (shift(1)) agar tidak terjadi data leakage. Isi riwayat yang belum tersedia dengan -1 agar tidak tertukar dengan nilai penjualan nol, dan batasi zero_streak maksimum 14.
Kelompok fitur yang wajib dibentuk:
Identitas Produk: varian_code, ukuran_code, pcs_per_porsi (hanya untuk tingkat menu–ukuran; tingkat varian memakai varian_code saja; tingkat adonan dasar tidak memakai fitur identitas produk).
Kalender (gunakan hanya fitur yang datanya benar-benar tersedia sesuai batasan proposal — jangan tambahkan cuaca, promosi, atau acara):
day_of_week, is_weekend, day_of_month
gap_hari_tutup (selisih hari kalender dari hari operasional sebelumnya dikurangi 1), is_after_closed
is_holiday, is_pre_holiday, is_post_holiday berdasarkan daftar hari libur nasional dan cuti bersama Indonesia tahun 2026.
Penanda Stok Habis: habis_kemarin (stok_habis digeser 1 hari operasional).
Lag Penjualan: lag_1, lag_2, lag_3, lag_7, lag_14.
Statistik Bergulir: roll_mean_3, roll_mean_7, roll_mean_14, roll_mean_28, roll_std_7, roll_max_7, dow_mean_4 (rata-rata 4 hari operasional yang sama terakhir).
Karakteristik Permintaan Terputus-putus (Intermittent) (untuk tingkat menu–ukuran dan varian): prev_is_zero, zero_count_7, hit_rate_7, hit_rate_14, nonzero_mean_14, zero_streak.
Alokasi Proporsi 28 Hari: Buat fungsi compute_size_proportions_28d(panel) untuk menghitung proporsi butir tiap ukuran per varian selama 28 hari operasional terakhir agar prediksi tingkat varian dapat dialokasikan ke ukuran (bukan sebagai fitur model).
5. Pelatihan & Ekspor Artefak (train_export_colab.py)
Buat skrip pelatihan yang dapat dijalankan di Google Colab maupun lokal untuk menghasilkan seluruh file di folder models/:
Pembagian Data Deret Waktu: 178 hari pengembangan (Walk-Forward Validation 5 fold, masing-masing 21 hari uji: latih 73/94/115/136/157 hari) dan 30 hari terakhir sebagai hold-out.
Konfigurasi Random Forest Regression (scikit-learn):
Tingkat Kombinasi Varian–Ukuran (rf_menu_ukuran.joblib): n_estimators=200, kandidat criterion (squared_error, poisson), max_depth=[6, 10], min_samples_leaf=[5, 15], random_state=42.
Tingkat Varian (rf_varian.joblib) & Tingkat Adonan Dasar (rf_adonan.joblib): n_estimators=300, criterion='squared_error', max_features=0.6, kandidat max_depth=[3, 5], min_samples_leaf=[3, 8], random_state=42.
Pilih hiperparameter terbaik berdasarkan RMSE rata-rata antarfold. Simpan setiap model bersama daftar urutan kolom fitur ({"model": model, "features": list(X.columns)}).
Batasi seluruh nilai prediksi negatif menjadi 0.
Kuantil Residual (models/quantiles.json):
Kumpulkan residual out-of-sample () dari 5 fold walk-forward pada tingkat adonan dasar, lalu hitung kuantil  untuk level layanan .
Ringkasan Evaluasi (models/eval_metrics.json):
Simpan skor 7 metrik (MAE, RMSE, R², WAPE, MASE, MAPE pada aktual > 0, Bias), hasil 5 metode pembanding (rata-rata historis, rata-rata 7 hari, lag-1, rata-rata 4 hari yang sama, dan TSB), hasil uji Diebold–Mariano (), serta simulasi level layanan pada hold-out (proporsi hari tercukupi, rata-rata sisa butir, rata-rata kekurangan butir).
6. Fitur & Halaman Web Flask (app.py & templates/)
Implementasikan seluruh fitur berikut dengan antarmuka bersih, responsif, dan bahasa Indonesia yang mudah dipahami pemilik UMKM:
Halaman Unggah & Validasi Data (/):
Form unggah file .xlsx dengan pesan flash sukses, peringatan selisih produksi, atau error validasi yang spesifik.
Tombol Unduh Template Excel Baku (.xlsx) yang secara otomatis mengunduh contoh workbook berisi Sheet Penjualan dan Sheet Produksi sesuai format kolom wajib.
Menampilkan status dataset aktif (jumlah hari operasional, rentang tanggal, total baris).
Halaman Prediksi & Rekomendasi Produksi (/prediksi):
Wajib memeriksa apakah data sudah diunggah; jika belum, arahkan kembali ke halaman Unggah dengan peringatan.
Pemilih tanggal prediksi khusus untuk 1 hari operasional berikutnya setelah tanggal terakhir di dataset; tolak dan tampilkan pesan error jika tanggal kosong atau berada pada/sebelum tanggal terakhir dataset.
Pemilih Level Layanan Kuantil (50%, 60%, 70%, 80% sebagai bawaan, 90%, 95%).
Hitung rekomendasi produksi adonan dasar:

dalam satuan butir (tidak pernah negatif, dibulatkan ke atas).
Tampilkan:
Ringkasan rekomendasi total adonan dasar (prediksi dasar + penyangga kuantil = total butir) beserta catatan bahwa data pada hari stok habis merupakan batas bawah permintaan.
Tabel rincian prediksi per kombinasi varian–ukuran dan rekap per varian dalam satuan porsi dan butir.
Tabel perbandingan ringkas rekomendasi untuk seluruh level layanan (50%–95%).
Tombol Cetak Rencana Produksi (window.print()) dengan tampilan cetak yang rapi untuk dibawa ke dapur.
Halaman Ringkasan Penjualan per Varian (/ringkasan):
Rekap penjualan historis seluruh varian (total porsi, total butir, persentase kontribusi).
Sorotan khusus untuk varian terlaris dan varian kurang laris, dilengkapi grafik batang ringan.
Halaman Evaluasi Model (/evaluasi):
Memuat models/eval_metrics.json dan menampilkannya secara terstruktur: tabel 7 metrik (Walk-Forward & Hold-out), perbandingan terhadap 5 metode pembanding, hasil uji Diebold–Mariano, serta tabel evaluasi dampak level layanan (kecukupan hari, rata-rata sisa, rata-rata kekurangan).
7. Ketentuan Output
Tuliskan kode lengkap untuk setiap file tanpa menyingkat bagian logika penting (... atau # TODO).
Pastikan aplikasi menangani kondisi awal dengan aman (jika berkas di models/ belum dibuat, tampilkan pesan informatif untuk menjalankan train_export_colab.py terlebih dahulu, bukan crash).
Akhiri dengan perintah terminal singkat untuk membuat virtual environment, menginstal requirements.txt, melatih/mengekspor model, dan menjalankan python app.py.

