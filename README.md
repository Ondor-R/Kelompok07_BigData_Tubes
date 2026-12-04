# Analisis Komparatif dan Klasifikasi Kualitas Udara di Dua Titik Malaysia serta Indikasi Keterkaitannya dengan aktivitas Karhutla di Indonesia

Tugas Besar Mahadata (IF25-40402) — Program Studi Teknik Informatika, Institut Teknologi Sumatera.
Kelompok 07 — Dosen pengampu: Meida Cahyo Untoro, S.Kom., M.Kom.

## 1. Ringkasan

Proyek ini mengklasifikasikan kategori kualitas udara (AQI berbasis PM2.5, standar EPA terbaru) per jam di dua titik pemantauan di Malaysia, yaitu Taman Tun Dr. Ismail (TTDI, Kuala Lumpur) dan Tambulaung (Sabah). Data berasal dari OpenAQ (diambil lewat OpenAQ API), mencakup 1 Januari sampai 28 Oktober 2026 dengan resolusi per jam (71.655 baris mentah dalam format long). Data disimpan di HDFS dan diolah dengan PySpark: pembersihan dan EDA, pembuatan label serta fitur (lag PM2.5, rata-rata bergerak 3 jam, PM1, jumlah partikel `um003`, suhu, kelembapan, dan jam dalam bentuk sin/cos), lalu pemodelan dengan Spark MLlib. Dua model dibandingkan, yaitu Logistic Regression (multinomial) dan SVM linear (`OneVsRest(LinearSVC)`), dengan pembagian data berdasarkan waktu (latih Januari–Agustus, uji September–Oktober) dan kelas "Tidak sehat" ke atas digabung menjadi satu kelas sehingga ada 4 kelas. Pada data uji, Logistic Regression mencapai accuracy 0,8735 dan macro-F1 0,8676, sedangkan SVM linear mencapai accuracy 0,7579 dan macro-F1 0,7454. Kedua model dibandingkan dengan dua baseline sederhana: baseline mayoritas (accuracy 0,2670) jauh di bawah kedua model, sedangkan baseline persistence (kategori jam ini sama dengan jam sebelumnya, accuracy 0,8878 dan macro-F1 0,8828) sedikit di atas Logistic Regression. Hasil ditampilkan dalam dasbor web interaktif (Chart.js).

## 2. Anggota dan Peran

| Nama | NIM | Peran | Akun Git |
|------|-----|-------|----------|
| Muhammad Nelwan Fakri | 122140173 | Visualisasi dan kinerja | yeremiasitumorang70-bit |
| Yeremia Situmorang | 123140048 | Data engineer | shrxxxk |
| Ali Akbar | 123140162 | Koordinator dan etika | AliAkbar162 |
| Reyhan Oktavian Putra | 123140202 | Analis dan model | Ondor-R |

## 3. Arsitektur Pipeline

<img width="1800" height="2302" alt="diagram_arsitektur_pipeline" src="https://github.com/user-attachments/assets/f3a5a440-57cd-406b-a991-db7277c8094e" />

Data mentah dikumpulkan dari OpenAQ API memakai notebook Google Colab ([tautan kode pengambilan data](https://colab.research.google.com/drive/1TK611T_v8gNNiQuSeG8iJbGastB3FhnA?usp=sharing)), lalu digabung menjadi satu CSV (`GabunganDataset_BigData.csv`) dan diunggah ke HDFS. Notebook EDA membersihkan data dan menyimpannya ke HDFS (`/openaq/clean/eda_wide`) serta salinan lokal untuk dilihat sendiri. Notebook persiapan data membaca salinan HDFS tersebut, membuat label AQI dan fitur, lalu menyimpannya sebagai Parquet (`/openaq/clean/aqi_fitur`). Notebook prototipe MLlib membaca Parquet itu, melatih dan mengevaluasi model, menyimpan model ke HDFS (`/openaq/models`), dan mengekspor hasilnya ke CSV untuk dasbor.

| Tahap | Teknologi | Berkas utama |
|-------|-----------|--------------|
| Ingesti | OpenAQ API, Google Colab, unggah ke HDFS | notebook Colab (lihat tautan di atas) |
| Penyimpanan | HDFS (Docker), format CSV dan Parquet | `hdfs://namenode:9000/openaq/{raw,clean,models}` |
| Pemrosesan | Spark DataFrame dan Spark SQL (PySpark) | `notebooks/Kelompok07_eda.ipynb`, `notebooks/Kelompok07_Persiapan_Data.ipynb` |
| Analitik dan ML | Spark MLlib: Logistic Regression dan SVM linear (OvR LinearSVC) | `notebooks/Kelompok07_Minggu10_Prototipe_MLlib.ipynb` |
| Visualisasi | Dasbor web (HTML, JavaScript, Chart.js 4.4.1) | `dashboard/index.html`, `dashboard/data/data.js` |

## 4. Data

- Sumber: OpenAQ (diakses lewat OpenAQ API, 2026), dua lokasi: Taman Tun Dr. Ismail (lat 3,141111; lon 101,6275) dan Tambulaung (lat 6,226897; lon 116,4517). Tautan: https://openaq.org
- Lisensi atau izin: mengikuti ketentuan OpenAQ dan penyedia data sensor. [Isi lisensi spesifik dataset]
- Ukuran dan format: 71.655 baris dan 19 kolom (CSV, 15,6 MB), format long (satu baris per parameter per jam) dengan lima parameter: `pm1`, `pm25`, `um003`, `temperature`, `relativehumidity`. Setelah dibersihkan menjadi format wide: 14.406 baris (7.203 per lokasi, per jam) dengan 7 kolom. Setelah pembuatan fitur, tersisa 13.135 baris siap model.
- Cara memperoleh data: jalankan notebook Colab pengambilan data OpenAQ, gabungkan kedua lokasi menjadi `GabunganDataset_BigData.csv`, lalu unggah ke HDFS di `/openaq/raw/`.
- Data pribadi: tidak. Data berupa pengukuran sensor kualitas udara di titik lokasi, tanpa informasi individu.

Hasil pembersihan di notebook EDA:

| Masalah | Penanganan | Jumlah |
|---------|-----------|--------|
| Struktur long | Pivot ke wide | 71.655 baris menjadi 14.331 baris |
| Duplikasi kunci (lokasi, parameter, jam) | Tidak ada | 0 |
| Jam yang hilang | Dilengkapi sebagai baris kosong (tidak diisi nilai karangan) | 75 jam |
| PM2.5 bernilai 0 | Dianggap error sensor, diubah menjadi kosong | 688 |
| PM2.5 kosong total (nol + jam hilang) | Baris dibuang saat pembuatan fitur | 763 (TTDI 23, Tambulaung 740) |
| Pencilan IQR | Dipertahankan karena bisa mencerminkan kejadian polusi nyata | pm25 4,07%, pm1 2,10%, um003 4,67% |

## 5. Lingkungan dan Versi

| Komponen | Versi |
|----------|-------|
| Sistem operasi | Windows dengan Docker (kontainer Jupyter dan HDFS) |
| Python | 3.13.18 |
| Apache Spark | 4.2.1 |
| Hadoop (HDFS) | 3.2.1 |
| Pustaka lain | lihat `requirements.txt` (numpy, pandas, matplotlib, pyspark) |

## 6. Cara Menjalankan Ulang

Semua notebook dijalankan dari atas ke bawah di Jupyter yang terhubung ke Spark dan HDFS (`hdfs://namenode:9000`), dengan urutan berikut.

```bash
# 1. Klon repositori
git clone [tautan-repositori]
cd [nama-repositori]

# 2. Jalankan lingkungan (Docker: HDFS, Spark, Jupyter)
docker compose up -d

# 3. Siapkan data: unggah GabunganDataset_BigData.csv ke HDFS
#    hdfs://namenode:9000/openaq/raw/GabunganDataset_BigData.csv

# 4. Jalankan notebook berurutan di Jupyter (folder notebooks/)
#    a. Kelompok07_eda.ipynb                      -> /openaq/clean/eda_wide + gambar di hasil_eda/
#    b. Kelompok07_Persiapan_Data.ipynb           -> /openaq/clean/aqi_fitur (Parquet)
#    c. Kelompok07_Minggu10_Prototipe_MLlib.ipynb -> /openaq/models + metrik baseline + CSV di dashboard/data/

# 5. Buka dasbor
cd dashboard
python -m http.server 8000      # lalu buka http://localhost:8000
```

Dasbor juga bisa dibuka langsung dengan membuka `dashboard/index.html`; data dimuat dari bundel `data.js`. Seed acak yang dipakai: 42 (hanya dokumentasi, karena pembagian data berdasarkan waktu sehingga tidak ada pengacakan). Waktu latih pada data ini: Logistic Regression 5,9 detik dan SVM linear 24,5 detik. [Perkiraan waktu total eksekusi semua notebook]

## 7. Hasil Utama

Tugas: klasifikasi 4 kelas AQI per jam. Kelas 0 Baik (PM2.5 ≤ 9,0), 1 Sedang (≤ 35,4), 2 Tidak sehat bagi kelompok sensitif (≤ 55,4), 3 Tidak sehat atau lebih buruk (> 55,4). Data latih: 10.487 baris (sebelum 1 September 2026 waktu lokal), data uji: 2.648 baris (1 September 2026 dan sesudahnya).

Fitur (11): `pm25_lag1`, `pm25_lag2`, `pm25_lag3`, `pm25_ma3`, `pm1_lag1`, `um003_lag1`, `temperature_lag1`, `relativehumidity_lag1`, `jam_sin`, `jam_cos`, `is_ttdi`. PM2.5 pada jam yang sama tidak dipakai sebagai fitur untuk mencegah kebocoran data.

Hasil pada data uji:

| Model atau konfigurasi | Accuracy | Macro-F1 | F1 berbobot | Waktu latih (detik) |
|------------------------|----------|----------|-------------|---------------------|
| Baseline mayoritas | 0,2670 | 0,1054 | 0,1125 | tanpa pelatihan |
| Baseline persistence | 0,8878 | 0,8828 | 0,8878 | tanpa pelatihan |
| Logistic Regression (multinomial) | 0,8735 | 0,8676 | 0,8723 | 5,9 |
| SVM linear (OvR LinearSVC) | 0,7579 | 0,7454 | 0,7505 | 24,5 |

Hasil pada data latih: Logistic Regression accuracy 0,8794 dan macro-F1 0,8682; SVM linear accuracy 0,8359 dan macro-F1 0,8214.

Baseline (dihitung pada data uji dengan fungsi metrik yang sama seperti kedua model, bagian "Baseline" di notebook MLlib):

- **Mayoritas:** selalu menebak kelas terbanyak di data latih (kelas 1, Sedang). Menjadi batas bawah: model yang berguna harus jauh di atasnya.
- **Persistence:** kategori jam t ditebak sama dengan kategori PM2.5 jam t−1 (`pm25_lag1` dipetakan ke kategori dengan batas EPA yang sama). Tidak memerlukan pelatihan dan hanya memakai informasi sampai jam t−1, sama seperti model, sehingga perbandingannya adil. Baseline ini kuat karena PM2.5 berubah pelan antar jam.

Akurasi data uji per lokasi:

| Model | TTDI | Tambulaung |
|-------|------|------------|
| Logistic Regression | 0,893 | 0,853 |
| SVM linear | 0,862 | 0,645 |

Beberapa temuan:

- Rata-rata PM2.5 TTDI lebih tinggi daripada Tambulaung hampir di semua bulan, dan keduanya paling tinggi pada September–Oktober 2026 (TTDI 69,5 dan 78,3 µg/m³; Tambulaung 40,6 dan 20,0 µg/m³).
- SVM linear paling sering salah pada kelas 2 (Tidak sehat bagi kelompok sensitif): 339 dari 688 jam diprediksi sebagai kelas 1 (Sedang), sehingga recall kelas 2 hanya 0,429 (Logistic Regression: 0,766).
- Kedua model jauh melampaui baseline mayoritas (accuracy 0,2670), tetapi baseline persistence (accuracy 0,8878; macro-F1 0,8828) sedikit mengungguli Logistic Regression (selisih sekitar 0,014 accuracy) dan jauh mengungguli SVM linear. Jadi nilai tambah model atas tebakan "sama seperti jam lalu" masih terbatas pada prototipe ini. Persistence juga paling sering salah di kelas 2: 110 dari 688 jam (49 ke kelas 1 dan 60 ke kelas 3), pola yang mirip Logistic Regression karena kelas ini berada di perbatasan dua kategori.
- Distribusi kelas bergeser antara data latih dan data uji (kelas 3 hanya 413 jam di data latih, tetapi 941 jam di data uji), sehingga pembagian berdasarkan waktu lebih berat daripada pengacakan.

## 8. Struktur Repositori

```text
.
├── dashboard/
│   ├── data.js
│   ├── index.html
│   └── data/           # CSV hasil model
├── data/               # menyimpan file2 csv data mentah, setelah eda, dan setelah persiapan (hanya untuk dilihat manual, semua data ini jga disimpan di HDFS)
├── notebooks/
│   ├── hasil_eda/      # png chart hasil eda
│   ├── Kelompok07_eda.ipynb
│   ├── Kelompok07_Minggu10_Prototipe_MLlib.ipynb
│   └── Kelompok07_Persiapan_Data.ipynb
├── docker-compose.yml
├── README.md
└── requirements.txt
```

## 9. Etika, Keamanan, dan Lisensi

Data hanya berisi pengukuran sensor kualitas udara dan tidak memuat data pribadi. Keterbatasan yang perlu diperhatikan: (1) hanya dua lokasi dan satu periode (Januari–Oktober 2026), sehingga hasil belum tentu berlaku untuk lokasi atau musim lain; (2) kelas kualitas udara terburuk jarang muncul di data latih, sehingga kelas "Tidak sehat" ke atas digabung menjadi satu kelas; (3) PM2.5 bernilai 0 dianggap error sensor dan jam yang hilang tidak diisi, sehingga baris tersebut tidak ikut dimodelkan, terutama di Tambulaung; (4) prediksi hanya memakai pengukuran sensor jam-jam sebelumnya dan belum memakai data penyebab seperti titik panas atau angin, sehingga hasil ini tidak membuktikan hubungan sebab-akibat dengan kebakaran hutan dan lahan; (5) model hanya prototipe tanpa penyetelan hiperparameter dan belum melampaui baseline persistence, sehingga perbaikan (penyetelan, data musim kabut asap, fitur tambahan) masih diperlukan. Pastikan tidak ada kata sandi, kunci API (termasuk kunci OpenAQ di notebook Colab), atau data pribadi di repositori.

## 10. Pustaka dan Ucapan Terima Kasih

- OpenAQ — sumber data kualitas udara (https://openaq.org). [Lisensi data]
- Apache Spark (PySpark dan MLlib) dan Apache Hadoop HDFS — Apache License 2.0.
- Pustaka Python: numpy, pandas, matplotlib.
- Kategori AQI mengacu pada batas PM2.5 US EPA versi terbaru.