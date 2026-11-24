# Deployment Ubuntu (Nginx + Gunicorn)

Panduan ini untuk VPS Ubuntu dengan domain yang sudah mengarah ke server. Perintah di bawah adalah contoh; sesuaikan domain dan lokasi aplikasi. Belum ada server yang dikonfigurasi dari workspace ini.

## 1. Pasang paket dan siapkan aplikasi

```bash
sudo apt update
sudo apt install python3-venv nginx certbot python3-certbot-nginx
sudo useradd --system --user-group --home-dir /opt/dimsum-serasa --create-home --shell /usr/sbin/nologin dimsum-serasa
```

Tempatkan kode aplikasi, misalnya di `/opt/dimsum-serasa/app`, lalu buat virtual environment dan pasang dependensi:

```bash
cd /opt/dimsum-serasa/app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install gunicorn
```

Gunicorn belum dicantumkan di `requirements.txt`; untuk deployment yang dapat direproduksi, tetapkan dan pin versi Gunicorn yang disetujui di manifest dependensi deployment.

Aplikasi perlu menulis dataset dan model. Pastikan akun layanan yang akan menjalankannya memiliki akses tulis ke direktori `data/` dan `models/`, tanpa memberi hak tulis ke seluruh sistem.

Setelah menyalin kode ke direktori aplikasi, berikan kepemilikan hanya pada direktori data dan model:

```bash
sudo chown -R dimsum-serasa:dimsum-serasa /opt/dimsum-serasa/app/data /opt/dimsum-serasa/app/models
```

## 2. Atur kredensial dan secret

Aplikasi memerlukan `ADMIN_USERNAME` dan `ADMIN_PASSWORD_HASH` di semua mode. Buat hash kata sandi dengan prompt tersembunyi:

```bash
.venv/bin/python -c 'from getpass import getpass; from werkzeug.security import generate_password_hash; print(generate_password_hash(getpass("Kata sandi admin: ")))'
```

Buat secret sesi acak:

```bash
.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(48))'
```

Buat file environment, misalnya `/etc/dimsum-serasa.env`, yang hanya dapat dibaca root dan akun layanan:

```ini
APP_ENV=production
FLASK_SECRET_KEY=<secret-acak>
ADMIN_USERNAME=<nama-admin>
ADMIN_PASSWORD_HASH=<hash-yang-dihasilkan>
```

Atur pemilik dan izin file agar hanya root dan grup layanan yang dapat membacanya:

```bash
sudo chown root:dimsum-serasa /etc/dimsum-serasa.env
sudo chmod 640 /etc/dimsum-serasa.env
```

Jangan commit file ini atau memasukkan nilai rahasia ke konfigurasi Nginx. `FLASK_SECRET_KEY` harus tetap sama antar-restart. Cookie sesi produksi memakai `Secure`, sesi admin berlaku 12 jam, dan aplikasi menolak berjalan melalui `python app.py`.

## 3. Jalankan sebagai layanan systemd

Contoh `/etc/systemd/system/dimsum-serasa.service` untuk aplikasi di `/opt/dimsum-serasa/app` dengan akun layanan `dimsum-serasa`:

```ini
[Unit]
Description=Dimsum Serasa Flask application
After=network.target

[Service]
Type=simple
User=dimsum-serasa
Group=dimsum-serasa
WorkingDirectory=/opt/dimsum-serasa/app
EnvironmentFile=/etc/dimsum-serasa.env
ExecStart=/opt/dimsum-serasa/app/.venv/bin/gunicorn --workers 1 --threads 4 --bind 127.0.0.1:8000 --access-logfile - --error-logfile - app:app
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ReadWritePaths=/opt/dimsum-serasa/app/data /opt/dimsum-serasa/app/models

[Install]
WantedBy=multi-user.target
```

Gunakan satu worker Gunicorn: status dan lock pelatihan saat ini disimpan di memori proses dan tidak dibagi antar-worker. Pastikan direktori data dan model ada serta dapat ditulis akun layanan. Setelah membuat file unit:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now dimsum-serasa
sudo systemctl status dimsum-serasa
```

Gunicorn hanya mendengarkan di `127.0.0.1`, bukan antarmuka publik.

## 4. Konfigurasikan Nginx dan batasi login

Di `/etc/nginx/conf.d/dimsum-rate-limit.conf` (konteks `http`), batasi permintaan login berdasarkan alamat IP:

```nginx
limit_req_zone $binary_remote_addr zone=dimsum_login:10m rate=5r/m;
```

Contoh blok situs HTTP awal di `/etc/nginx/sites-available/dimsum-serasa`:

```nginx
server {
    listen 80;
    server_name dimsum.example.com;
    client_max_body_size 17m;

    location = /login {
        limit_req zone=dimsum_login burst=5 nodelay;
        limit_req_status 429;
        include proxy_params;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_pass http://127.0.0.1:8000;
    }

    location / {
        include proxy_params;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_pass http://127.0.0.1:8000;
    }
}
```

Aktifkan situs, periksa konfigurasi, lalu minta Certbot memasang TLS:

```bash
sudo ln -s /etc/nginx/sites-available/dimsum-serasa /etc/nginx/sites-enabled/dimsum-serasa
sudo nginx -t
sudo systemctl reload nginx
sudo certbot --nginx -d dimsum.example.com
```

Pastikan konfigurasi HTTPS hasil Certbot tetap memiliki batas `client_max_body_size 17m;`, proxy ke `127.0.0.1:8000`, serta aturan pembatasan laju pada lokasi `/login`. Batas 17 MiB mencakup file Excel maksimum 16 MiB dan overhead multipart. Sesuaikan laju login dan burst dengan kebutuhan operasional.

## 5. Verifikasi sebelum digunakan

- Pastikan DNS domain mengarah ke server dan firewall hanya membuka SSH, HTTP, dan HTTPS.
- Pastikan `sudo nginx -t` berhasil dan sertifikat HTTPS valid.
- Periksa `sudo systemctl status dimsum-serasa` serta log dengan `sudo journalctl -u dimsum-serasa`.
- Pastikan login berhasil melalui HTTPS dan percobaan login berlebih mendapat HTTP 429.
- Pastikan semua POST dari formulir dan klien AJAX menyertakan token CSRF. Klien khusus dapat mengambil token dari meta `csrf-token` pada halaman yang sudah terautentikasi.
- Jangan paparkan aplikasi ke internet sebelum semua langkah ini selesai.
