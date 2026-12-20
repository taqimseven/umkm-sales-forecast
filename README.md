# UMKM Insight — Prediksi Penjualan & Rekomendasi Stok

Aplikasi analisis penjualan UMKM berbasis **Python, Scikit-learn, dan Streamlit**. Proyek ini menggabungkan dashboard bisnis, peramalan penjualan per produk, evaluasi model time series, dan rekomendasi restok berdasarkan estimasi kebutuhan persediaan.

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> Proyek edukasi/open source untuk portofolio data science dan referensi pengembangan tugas akhir. Dataset bawaan dibuat secara sintetis, bukan data bisnis nyata. Hasilnya bukan jaminan performa atau saran persediaan untuk bisnis tertentu.

## Isi README

- [Fitur](#fitur)
- [Screenshot aplikasi](#screenshot-aplikasi)
- [Quick start](#quick-start)
- [Cara menggunakan](#cara-menggunakan)
- [Dataset](#dataset)
- [Metodologi forecasting](#metodologi-forecasting)
- [Rekomendasi stok](#rekomendasi-stok)
- [Hasil eksperimen demo](#hasil-eksperimen-demo)
- [Struktur proyek](#struktur-proyek)
- [Pengujian](#pengujian)
- [Publikasi GitHub](#publikasi-github)
- [Pengembangan tugas akhir](#pengembangan-tugas-akhir)
- [Keterbatasan](#keterbatasan)

## Latar belakang

UMKM sering kali belum memiliki sistem untuk melihat tren permintaan dan menentukan jumlah stok yang perlu disiapkan. Keputusan persediaan yang hanya berdasarkan perkiraan manual dapat berisiko menghasilkan stok berlebih atau kekosongan barang.

UMKM Insight mendemonstrasikan alur kerja sederhana: data penjualan harian divalidasi, pola historis dianalisis, prediksi permintaan dihitung melalui model machine learning, lalu proyeksi kebutuhan diterjemahkan menjadi rekomendasi jumlah pemesanan.

## Fitur

| Modul | Fungsi |
| --- | --- |
| Overview | KPI pendapatan, unit terjual, rata-rata harian, produk terlaris, tren dan peringkat produk |
| Prediksi | Forecast per produk dan total penjualan 7–30 hari, estimasi omzet, unduh CSV |
| Rekomendasi stok | Pengaturan lead time, periode tinjau, buffer dan stok aktual; jumlah restok dan status risiko |
| Evaluasi model | Perbandingan Random Forest vs Seasonal Naive, MAE/RMSE/WAPE, grafik aktual vs prediksi |
| Dataset | Dataset demo, unggah CSV sendiri, validasi masukan, pratinjau dan ekspor |

Aplikasi berjalan lokal tanpa API key, akun, database, atau akses internet selain saat instalasi dependensi. Model dilatih saat dataset baru diproses; hasilnya di-cache sehingga pengubahan filter lebih cepat.

## Screenshot aplikasi

Tangkapan layar berikut diambil dari **aplikasi Streamlit yang benar-benar dijalankan di localhost**, menggunakan browser Chromium headless pada 20 Desember 2026. Semua angka menggunakan dataset bawaan yang **sintetis** (2.745 baris, 5 produk, 549 hari); bukan data UMKM nyata. Tidak ada mockup atau gambar AI.

### 1. Overview — dashboard analisis penjualan

Ringkasan KPI (pendapatan, unit terjual, rata-rata harian), tren pendapatan, peringkat produk dan tabel ringkasan. Pengguna dapat memfilter produk serta periode tanggal melalui sidebar. Pada agregasi mingguan, minggu pertama/terakhir dari rentang filter dapat berisi kurang dari tujuh hari sehingga totalnya tidak langsung sebanding dengan minggu penuh.

![Screenshot dashboard Overview](docs/screenshots/01-overview.png)

### 2. Prediksi — forecasting 14 hari

Grafik membandingkan riwayat 60 hari dengan prediksi 14 hari berikutnya. Dashboard menampilkan estimasi permintaan, omzet berdasarkan harga satuan terakhir, dan prediksi per produk dengan metode terpilih.

![Screenshot prediksi penjualan](docs/screenshots/02-forecast.png)

### 3. Rekomendasi stok — inventory planning

Contoh penggunaan lead time 3 hari, periode tinjau 7 hari, dan buffer 2 hari. Tabel menampilkan stok yang tersedia, target, jumlah saran restok dan status risiko masing-masing produk.

![Screenshot rekomendasi persediaan](docs/screenshots/03-inventory.png)

### 4. Evaluasi model — actual vs predicted

Membandingkan nilai aktual dengan prediksi Random Forest dan Seasonal Naive pada jendela pengujian independen. MAE gabungan demo 5,89 unit per produk-hari dan WAPE 21,2% (pembulatan tampilan), bukan akurasi yang dijamin pada data nyata.

![Screenshot evaluasi model](docs/screenshots/04-evaluation.png)

<details>
<summary><strong>Lihat screenshot tambahan: dataset, upload CSV, dan validasi</strong></summary>

### 5. Dataset — pratinjau transaksi

![Screenshot dataset penjualan](docs/screenshots/05-dataset.png)

### 6. Upload CSV — data valid

File sintetis `sample_sales.csv` sengaja diunggah kembali untuk menguji alur upload di browser. Data berhasil dibaca dan dashboard menampilkan hasil perhitungan.

![Screenshot upload CSV berhasil](docs/screenshots/06-upload-csv.png)

### 7. Upload CSV — data tidak valid

File uji yang tidak memiliki seluruh kolom wajib ditolak dengan pesan error, alih-alih menyebabkan aplikasi gagal berjalan.

![Screenshot validasi CSV gagal](docs/screenshots/07-invalid-csv.png)

</details>

Seluruh file gambar disimpan dalam folder [docs/screenshots/](docs/screenshots/) menggunakan path relatif supaya otomatis tampil di README GitHub setelah repository dipush.

**Reproduksi screenshot (opsional):** setelah membuat virtual environment dan memasang dependensi, jalankan dari root proyek:

```bash
python -m pip install -r requirements-screenshot.txt
python -m playwright install chromium
python -m scripts.capture_screenshots
```

Script memulai server lokal, membuka setiap tab, mengambil screenshot PNG, menguji upload valid/invalid, lalu menghentikan server. Jika Chromium sudah terpasang, gunakan `--browser-path PATH_KE_CHROMIUM`.

## Pratinjau hasil eksperimen

![Grafik riwayat, prediksi, dan evaluasi demo](docs/forecast-demo.png)

Visual eksperimen terpisah ini dihasilkan oleh model dari dataset proyek. Screenshot dashboard interaktif tersedia di bagian sebelumnya.

## Quick start

### Prasyarat
- Python **3.12** (versi yang digunakan untuk pengujian; Python 3.11 juga sesuai dengan rentang dependensi, tetapi belum diuji langsung).
- Terminal/PowerShell, pip, dan browser.
- Git jika ingin mengunggah proyek ke GitHub.

Ekstrak arsip proyek, lalu buka terminal di folder `umkm-sales-forecast` yang memuat `app.py`.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Buka URL lokal yang tercetak di terminal (biasanya **http://localhost:8501**). Pilih **Dataset demo** untuk langsung mencoba semua fitur. Pelatihan pertama mungkin membutuhkan beberapa detik.

Untuk menghentikan aplikasi, tekan `Ctrl+C`.

Jika port 8501 sedang dipakai:

```bash
python -m streamlit run app.py --server.port 8502
```

Jalankan perintah terakhir dengan interpreter virtual environment yang sama seperti perintah instalasi sebelumnya.

### Dependency utama

| Paket | Peran |
| --- | --- |
| Streamlit | UI dashboard dan interaksi |
| Pandas | Validasi, agregasi dan manipulasi data |
| NumPy | Komputasi numerik dan pembuatan data sintetis |
| Scikit-learn | Random Forest Regressor dan metrik |
| Plotly | Grafik interaktif |

Lingkungan pengujian: Python 3.12.16, Streamlit 1.68.0, Plotly 6.9.0, pandas 2.2.3, NumPy 2.3.5, dan Scikit-learn 1.8.0. Lihat `requirements.txt` untuk rentang dependensi.

## Cara menggunakan

1. Pilih **Dataset demo** atau **Upload CSV** di sidebar.
2. Pilih produk yang ingin dianalisis. Filter tanggal hanya mengubah tampilan **Overview**; prediksi, evaluasi dan rekomendasi menggunakan seluruh riwayat produk.
3. Di tab **Prediksi**, ubah horizon 7–30 hari. Grafik memuat 60 hari aktual terakhir dan proyeksi. Pilih total atau satu produk.
4. Di **Rekomendasi Stok**, set lead time, periode tinjau, dan buffer. Ubah stok tersedia jika berbeda dari stok akhir dataset. Perubahan stok bersifat sementara, bukan pencatatan transaksi.
5. Tab **Evaluasi Model** menampilkan hasil pengujian 14 hari. Lihat kolom model terpilih dan kedua model pembanding.
6. Unduh CSV prediksi, rekomendasi stok atau hasil evaluasi untuk analisis lebih lanjut.

## Dataset

### Data bawaan

`data/sample_sales.csv` memuat **2.745 baris** (5 produk × 549 hari) dari **1 Juli 2024 sampai 31 Desember 2025**. Data dibangkitkan dengan seed 42 menggunakan pola tren moderat, variasi akhir pekan, variasi musiman, dan noise Poisson. Stok akhir disimulasikan dengan pengisian kembali ketika diperlukan; data demo tidak sengaja memasukkan permintaan yang hilang karena stok kosong.

Buat ulang dataset secara deterministik:

```bash
python scripts/generate_data.py
```

Perintah tersebut menimpa file demo bawaan; jangan gunakan path tersebut untuk menyimpan data bisnis asli.

### Skema CSV

| Kolom | Tipe | Keterangan |
| --- | --- | --- |
| `tanggal` | Tanggal | Format YYYY-MM-DD, tanpa jam |
| `produk` | String | Nama/SKU produk |
| `jumlah_terjual` | Integer ≥ 0 | Unit terjual di tanggal tersebut |
| `harga_satuan` | Number ≥ 0 | Harga per unit dalam rupiah (tanpa pemisah ribuan) |
| `stok_akhir` | Integer ≥ 0 | Unit tersedia setelah transaksi hari itu |

Contoh format (hanya potongan data, belum memenuhi minimal 90 hari):

```csv
tanggal,produk,jumlah_terjual,harga_satuan,stok_akhir
2025-01-01,Kopi Susu,24,18000,120
2025-01-02,Kopi Susu,27,18000,93
2025-01-03,Kopi Susu,0,18000,93
```

Ketentuan:
- Minimal **90 hari berturut-turut** dan rentang tanggal awal/akhir sama bagi semua produk.
- Satu baris unik per kombinasi tanggal dan produk; agregasikan transaksi terlebih dahulu.
- Hari yang memang tidak ada penjualan harus dicatat dengan unit 0 dan stok akhir sebenarnya. Jangan mengubah hari yang datanya hilang menjadi nol secara otomatis.
- Nama produk tidak kosong; tanggal dan nilai numerik valid; tidak ada nilai kosong atau negatif.
- Batas demo: maksimal 20 produk, 100.000 baris, 20 MB upload.
- Pendapatan historis dihitung sebagai unit terjual × harga satuan. Jika satu produk dijual dengan harga berbeda pada hari yang sama, gunakan harga rata-rata tertimbang atau ubah pipeline untuk menerima pendapatan transaksi langsung.

## Metodologi forecasting

### Arsitektur aplikasi

```mermaid
flowchart TD
    A[Dataset demo atau upload CSV] --> B[Validasi dan agregasi harian]
    B --> C[Dashboard riwayat]
    B --> D[Feature engineering per produk]
    D --> E[Train dan validasi kronologis]
    E --> F[Bandingkan Random Forest dan Seasonal Naive]
    F --> G[Uji pada 14 hari terakhir]
    F --> H[Latih ulang model terpilih dengan seluruh data]
    H --> I[Prediksi rekursif 1–30 hari]
    I --> J[Rekomendasi stok]
    G --> K[Dashboard evaluasi]
    I --> L[Dashboard prediksi]
    J --> M[Ekspor CSV]
```

### 1. Pembagian waktu (tanpa random split)

Untuk setiap produk, jika deret memiliki N hari:

| Bagian | Rentang | Kegunaan |
| --- | --- | --- |
| Training awal | Hari 1 s.d. N − 28 | Latih Random Forest |
| Validasi | Hari N − 27 s.d. N − 14 | Pilih metode dengan MAE paling kecil |
| Pengujian | Hari N − 13 s.d. N | Hitung metrik model pada data yang tidak dipakai untuk pemilihan |

Dengan 549 hari demo: training awal 521 hari (493 observasi setelah lag warm-up), validasi 14 hari, dan uji 14 hari. Pada pengujian, Random Forest dilatih ulang pada training + validasi. Aktual selama jendela uji tidak dipakai sebagai fitur; prediksi dibuat secara rekursif.

### 2. Feature engineering

- Sin/cos hari dalam minggu, sin/cos bulan, dan fitur akhir pekan.
- Penjualan lag 1, 7, 14 dan 28 hari.
- Rata-rata penjualan 7 dan 28 hari sebelumnya.

Semua fitur penjualan mengacu pada hari **sebelum** tanggal target. Fitur kalender dapat diketahui di muka. Tidak ada fitur dari stok masa depan atau harga masa depan; ini menghindari penggunaan informasi yang belum diketahui saat forecasting.

### 3. Model

**Random Forest Regressor**: 120 pohon, kedalaman maksimum 10, minimal 2 sampel per daun, random seed 42. Model dilatih terpisah untuk setiap produk.

**Seasonal Naive** (baseline): penjualan pada hari yang sama seminggu sebelumnya. Untuk horizon lebih panjang, model mengulang prediksi minggu pertama.

Model dengan MAE validasi lebih kecil dipilih; jika seri, baseline dipilih. Setelah evaluasi independen dilaporkan, model terpilih dilatih ulang pada seluruh riwayat untuk produksi forecast. Apabila baseline terpilih, tidak diperlukan pelatihan ulang karena langsung menggunakan tujuh hari terakhir.

### 4. Prediksi multi-step rekursif

Prediksi hari berikutnya menggunakan lag dan rolling dari histori. Prediksi tersebut dimasukkan ke histori untuk memperkirakan hari berikutnya; nilai aktual masa depan tidak tersedia. Semua prediksi nonnegatif dan dipertahankan sebagai pecahan (ekspektasi unit) hingga perencanaan stok, yang memakai pembulatan ke atas. Estimasi omzet adalah prediksi unit × harga satuan terakhir.

### 5. Metrik

Dengan y aktual, p prediksi, dan n jumlah observasi:

| Metrik | Rumus | Interpretasi |
| --- | --- | --- |
| MAE | sum(abs(y − p)) / n | Rata-rata error absolut (unit per produk per hari) |
| RMSE | sqrt(sum((y − p)^2) / n) | Error dengan penalti lebih besar untuk kesalahan besar (unit) |
| WAPE | 100 × sum(abs(y − p)) / sum(abs(y)) | Error absolut relatif terhadap total aktual (%) |

WAPE tidak terdefinisi jika total aktual nol; dashboard menampilkan nilai kosong/N/A. Nilai metrik lebih rendah berarti error lebih kecil. WAPE 20% bukan berarti setiap prediksi meleset tepat 20%, dan 100% − WAPE bukan ukuran akurasi klasifikasi.

## Rekomendasi stok

Heuristik kebijakan **order-up-to** yang transparan:

- `L`: lead time (hari).
- `R`: periode tinjau persediaan (hari).
- `B`: jumlah hari buffer.
- `D`: total forecasting unit dari hari 1 hingga hari L + R.
- `S`: stok tersedia saat ini (default stok akhir dataset).

```text
safety_stock = ceil((D / (L + R)) * B)
target_stock = ceil(D) + safety_stock
recommended_order = max(0, target_stock - S)
```

Contoh: prediksi 10 unit/hari, lead time 2 hari, periode tinjau 3 hari, buffer 2 hari, stok 40 unit. Total kebutuhan 50 unit, stok pengaman 20 unit, target 70 unit → rekomendasi restok 30 unit.

Status:
- **Risiko habis:** stok tersedia lebih rendah daripada prediksi permintaan selama lead time.
- **Perlu restok:** target stok lebih besar dari stok tersedia, tetapi belum masuk kategori risiko habis.
- **Stok cukup:** stok tersedia memenuhi target.

Pengaturan stok menggunakan forecast 30 hari terlepas dari horizon visual. Lead time dan periode tinjau maksimal masing-masing 14 hari sehingga total kebutuhan selalu berada dalam horizon.

## Hasil eksperimen demo

Hasil di bawah berasal dari pengujian 14 hari terakhir dataset sintetis (18–31 Desember 2025), bukan dari training set. Model dipilih **sebelum** mengukur hasil uji, berdasarkan MAE validasi.

| Produk | Model terpilih | MAE uji (unit) | RMSE uji (unit) | WAPE uji |
| --- | --- | ---: | ---: | ---: |
| Cookies | Random Forest | 3,50 | 4,22 | 22,56% |
| Keripik Singkong | Seasonal Naive | 6,93 | 8,75 | 29,48% |
| Kopi Susu | Random Forest | 8,02 | 10,60 | 21,14% |
| Roti Cokelat | Random Forest | 4,65 | 5,47 | 15,92% |
| Teh Lemon | Seasonal Naive | 6,36 | 7,34 | 19,31% |

MAE gabungan model terpilih adalah **5,89 unit per produk-hari** dan WAPE gabungan **21,18%** (total galat absolut terhadap total penjualan aktual). Random Forest dipilih untuk 3 dari 5 produk. Pada beberapa produk model baseline dapat mengungguli Random Forest, termasuk pada data uji; ini alasan pembanding sederhana tetap disertakan.

Hasil lengkap kedua metode: [docs/evaluation-demo.csv](docs/evaluation-demo.csv). Untuk mereproduksi tabel dan grafik, jalankan (dengan environment proyek):

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.run_experiment
```
 Hasil dapat sedikit berbeda pada versi pustaka lain. Jangan menafsirkan eksperimen sintetis ini sebagai bukti bahwa model efektif di bisnis nyata.

## Struktur proyek

```
umkm-sales-forecast/
├── app.py                       # Entry point Streamlit
├── src/
│   ├── __init__.py
│   ├── data.py                  # Validasi dan loading CSV
│   ├── forecast.py              # Fitur, model, prediksi, evaluasi
│   └── inventory.py             # Perhitungan target dan restok
├── data/
│   └── sample_sales.csv         # Dataset sintetis bawaan
├── scripts/
│   ├── generate_data.py         # Generator data reproducible
│   ├── run_experiment.py        # Reproduksi tabel dan grafik evaluasi
│   └── capture_screenshots.py   # Capture dan pengujian UI di browser
├── tests/
│   ├── test_core.py             # Unit & integration tests
│   └── test_app.py              # Smoke test interaksi UI
├── docs/
│   ├── evaluation-demo.csv      # Hasil evaluasi demo
│   ├── forecast-demo.png        # Visual prediksi dan evaluasi
│   └── screenshots/             # 7 tangkapan layar aplikasi
├── .streamlit/
│   └── config.toml              # Tema dan batas upload
├── .github/
│   └── workflows/
│       └── ci.yml               # CI otomatis GitHub Actions
├── .gitignore
├── requirements.txt
├── requirements-dev.txt         # Tambahan untuk reproduksi grafik
├── requirements-screenshot.txt  # Tambahan untuk capture browser
├── LICENSE
└── README.md
```

## Pengujian

Setelah menginstal dependensi, jalankan dari direktori proyek dengan Python virtual environment:

```bash
python -m unittest discover -s tests -v
```

Tidak perlu pytest. Tes mencakup:
- Pembacaan dataset demo, data harian tidak lengkap, duplikat, format tanggal invalid, angka negatif dan kolom hilang.
- Fitur lag, seasonal naive rekursif, horizon prediksi, prediksi nonnegatif.
- Pemeriksaan kebocoran data uji: mengubah aktual pada 14 hari uji tidak mengubah prediksi periode uji atau model yang dipilih.
- WAPE untuk permintaan aktual nol.
- Rekomendasi stok, status risiko, demand nol, dan parameter tidak valid.
- Smoke test Streamlit: tab, metrik, filter, horizon, perubahan lead time, simulasi upload CSV valid dan penolakan CSV invalid.

Workflow GitHub Actions menjalankan tes pada setiap push/pull request. Pada lingkungan pengujian proyek ini, **18 tes lolos** (termasuk simulasi upload pada versi Streamlit yang diuji). Server juga berhasil dimulai dan endpoint health merespons OK. Pengujian browser Chromium headless juga berhasil membuka seluruh lima tab, memproses file CSV valid, dan menolak CSV yang tidak memenuhi skema. Bukti tangkapan layar tersedia di [docs/screenshots/](docs/screenshots/). Pengujian ini menggunakan data sintetis dan tidak mencakup seluruh perangkat/browser.

### Troubleshooting

| Masalah | Solusi |
| --- | --- |
| `ModuleNotFoundError` | Instal requirements dengan interpreter Python yang digunakan untuk menjalankan Streamlit. |
| `Data tidak valid` | Periksa format kolom, data kosong, duplikat atau hari yang hilang. Unduh format CSV contoh dari sidebar. |
| Port sedang digunakan | Jalankan pada port berbeda dengan `--server.port 8502`. |
| Pelatihan pertama lambat | Tunggu proses pelatihan; gunakan jumlah produk yang sesuai batas demo. |
| Tidak bisa melihat app | Pastikan terminal Streamlit tetap berjalan dan buka URL yang tercetak di terminal. |

## Publikasi GitHub

1. Buat repository kosong publik bernama `umkm-sales-forecast` di akun GitHub milikmu. Tidak perlu inisialisasi README atau license baru jika akan memakai file proyek ini.
2. Dari folder proyek:

```bash
git init
git add .
git commit -m "Initial release: UMKM sales forecasting dashboard"
git branch -M main
git remote add origin https://github.com/USERNAME/umkm-sales-forecast.git
git push -u origin main
```

Ganti `USERNAME` dengan username GitHub milikmu. Jika Git meminta identitas commit, atur nama dan email Git milikmu. Login/push mengikuti metode autentikasi yang disediakan GitHub. Jangan unggah token, credential, atau data UMKM yang bersifat rahasia.

**Repository description:** Sales forecasting and inventory recommendations for small businesses using Random Forest, seasonal naive, and Streamlit.

**Topics:** `machine-learning`, `time-series`, `sales-forecasting`, `inventory-management`, `streamlit`, `scikit-learn`, `umkm`, `python`.

Untuk demo online, aplikasi dapat dipublikasikan pada hosting yang mendukung Streamlit dengan entry point `app.py` dan `requirements.txt`. Proyek ini belum di-deploy; tidak ada akun hosting atau repository publik yang dibuat otomatis.

## Pengembangan tugas akhir

Contoh ide penelitian (bukan judul atau hasil penelitian yang telah divalidasi):

> Perbandingan Random Forest Regression dan Seasonal Naive untuk Peramalan Penjualan serta Perencanaan Persediaan pada UMKM.

Pertanyaan riset:
1. Bagaimana performa kedua metode menggunakan dataset penjualan nyata?
2. Bagaimana pengaruh horizon dan penambahan fitur kalender/promosi terhadap error?
3. Bagaimana rekomendasi restok memengaruhi tingkat stockout dan biaya simpan dalam simulasi persediaan?

Ide kontribusi berikutnya:
- Gunakan dataset nyata yang telah mendapat izin dan dihapus identitas sensitifnya.
- Lakukan rolling-origin cross-validation lebih dari satu jendela, tuning hyperparameter hanya pada data training/validasi, dan pengujian horizon 7/14/30 hari.
- Tambahkan model pembanding lain (misalnya SARIMA, Gradient Boosting), fitur promosi dan hari libur dengan informasi yang tersedia pada waktu peramalan.
- Tambahkan prediction interval dan model safety stock berbasis ketidakpastian.
- Simulasikan stockout, biaya pesan, biaya simpan, batas kapasitas, MOQ dan service level.
- Bangun integrasi API POS, database, autentikasi, serta logging untuk penggunaan produksi.

Dokumentasi belajar lanjutan:
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/) — metode benchmark dan evaluasi time series.
- [Scikit-learn documentation](https://scikit-learn.org/stable/) — Random Forest dan metrik evaluasi.
- [Streamlit documentation](https://docs.streamlit.io/) — pembuatan dashboard.

Gunakan proyek ini sebagai referensi pembelajaran, pahami metodologinya, lakukan eksperimen sendiri, dan ikuti aturan atribusi serta etika akademik kampus.

## Keterbatasan

- Dataset sintetis memiliki pola tertentu; generalisasi pada data dunia nyata belum diverifikasi.
- Evaluasi memakai satu jendela 14 hari. Kinerja untuk horizon hingga 30 hari atau musim berbeda belum dibuktikan.
- Random Forest tidak secara eksplisit mengekstrapolasi tren di luar pola pelatihan; prediksi rekursif dapat menumpuk error.
- Transaksi penjualan bukan selalu permintaan: stockout, promosi, perubahan harga, retur, dan hari khusus belum dimodelkan.
- Buffer stok berbasis hari, bukan model probabilistik service level; rekomendasi tidak mempertimbangkan purchase order aktif, barang terkomitmen, MOQ, biaya, dan keterbatasan gudang.
- Tidak ada login, database persisten, atau autentikasi upload. Gunakan data fiktif/nonrahasia di demo publik.
- Model dan dataset diolah di memori; kapasitas proyek dibatasi untuk demo.

## Lisensi & kontribusi

MIT — baca [LICENSE](LICENSE). Kontribusi yang memperbaiki data validation, evaluasi, desain UI, dokumentasi atau pengujian sangat disambut. Jelaskan perubahan dan sertakan tes saat membuka pull request.
