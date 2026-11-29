# Klasifikasi Kualitas Udara Dua Titik di Malaysia dengan SVM dan Logistic Regression Berbasis Big Data (Spark dan HDFS)

**Mahadata (IF25-40402) | Kelompok 07 | Kelas Mahadata R | Institut Teknologi Sumatera**

Anggota:
- Muhammad Nelwan Fakri (122140173)
- Ali Akbar (123140162)
- Reyhan Oktavian Putra (123140202)
- Yeremia Situmorang (123140048)

## Deskripsi
Klasifikasi kategori kualitas udara (AQI, PM2.5, standar EPA) per jam pada dua titik pemantauan OpenAQ
di Malaysia (Taman Tun Dr. Ismail dan Tambulaung), 1 Januari - 28 Oktober 2026.
Data diambil dari OpenAQ API, dieksplorasi dan dibersihkan dengan PySpark (EDA), diberi label AQI dan fitur lag,
lalu dipakai untuk membandingkan **Logistic Regression** dan **SVM linear** (`OneVsRest(LinearSVC)`) memakai Spark MLlib.
SVM kernel RBF tidak tersedia di MLlib, sehingga prototipe memakai SVM linear.

Label AQI di Parquet tetap 5 tingkat, tetapi pada tahap pemodelan kelas 3 (Tidak sehat) dan kelas 4 (Sangat tidak sehat) **digabung menjadi satu kelas**, sehingga model memprediksi **4 kelas**. Alasannya: kelas 4 hanya punya 12 jam di data latih (dari sekitar 5 kejadian), terlalu sedikit untuk dipelajari model.

## Diagram arsitektur pipeline
<img width="1800" height="2302" alt="diagram_arsitektur_pipeline" src="https://github.com/user-attachments/assets/f3a5a440-57cd-406b-a991-db7277c8094e" />

Semua komponen berjalan di Docker pada satu komputer: HDFS single-node (namenode dan datanode) dan Jupyter yang sudah berisi Spark (mode lokal).

Prinsipnya: **setelah data mentah masuk HDFS, setiap tahap membaca dari HDFS dan menulis hasilnya ke HDFS.** Berkas di folder lokal `data/` dan `notebooks/` hanya salinan untuk dilihat sendiri, bukan masukan tahap berikutnya.

## Pengumpulan data (Google Colab)
Data diambil dari OpenAQ API memakai notebook Google Colab terpisah, dijalankan di luar Docker. Kodenya ada di tautan berikut:

**[Notebook Colab pengumpulan data OpenAQ](https://colab.research.google.com/drive/1TK611T_v8gNNiQuSeG8iJbGastB3FhnA?usp=sharing)**

| Item | Isi |
|---|---|
| Sumber | OpenAQ API |
| Lokasi | Taman Tun Dr. Ismail dan Tambulaung (Malaysia) |
| Periode | 1 Januari - 28 Oktober 2026, data per jam |
| Parameter | `pm1`, `pm25`, `um003`, `temperature`, `relativehumidity` |
| Keluaran | Data kedua lokasi digabung menjadi `data/GabunganDataset_BigData.csv` (format long, 71.655 baris), lalu diunggah ke HDFS pada langkah 6 |

Cara memakai: buka tautan Colab, jalankan sel dari atas ke bawah, unduh CSV gabungannya, lalu letakkan di folder `data/` proyek ini. Jika notebook memerlukan API key OpenAQ, buat sendiri di akun OpenAQ dan jangan menaruhnya di repositori.

## Alur notebook
| No | Notebook | Masukan (HDFS) | Keluaran di HDFS | Keluaran lokal |
|---|---|---|---|---|
| 1 | `Kelompok07_eda.ipynb` | `/openaq/raw/GabunganDataset_BigData.csv` (format long, 71.655 baris) | `/openaq/clean/eda_wide` (format wide, 14.406 baris) | `data/GabunganDataset_BigData_eda.csv`, 5 gambar di `notebooks/hasil_eda/` |
| 2 | `Kelompok07_Persiapan_Data.ipynb` | `/openaq/clean/eda_wide` | `/openaq/clean/aqi_fitur` (Parquet, 13.135 baris) | `data/GabunganDataset_BigData_ready.csv` (arsip) |
| 3 | `Kelompok07_Minggu10_Prototipe_MLlib.ipynb` | `/openaq/clean/aqi_fitur` | `/openaq/models/lr`, `/openaq/models/svm` (model 4 kelas) | `confusion_matrix_*.png`, CSV untuk dasbor |

### Isi notebook EDA (`Kelompok07_eda.ipynb`)
Seluruh perhitungan memakai Spark. Hanya hasil agregasi kecil yang diubah ke pandas untuk digambar.

| Bagian | Isi |
|---|---|
| 1. Gambaran data | Jumlah baris dan kolom, skema, periode, cakupan wilayah, jumlah data per lokasi dan parameter |
| 2. Kualitas data dan penanganannya | Nilai kosong, kolom konstan atau redundan, duplikasi kunci (lokasi, parameter, jam), nilai nol dan negatif, pivot long ke wide, jam yang hilang, PM2.5 bernilai 0, pencilan IQR |
| 3. Simpan hasil pembersihan | Menyimpan data wide ke HDFS (`/openaq/clean/eda_wide`) dan ke CSV lokal `GabunganDataset_BigData_eda.csv` |
| 4. Visualisasi eksplorasi | 5 gambar: tren rata-rata PM2.5 per bulan, pola per jam, distribusi kategori AQI per lokasi, korelasi antar variabel (Spark MLlib), boxplot berdasarkan IQR |

Keputusan penanganan data di EDA:
- Struktur long diubah menjadi wide dengan `pivot`, sehingga satu baris berisi satu lokasi pada satu jam (parameter: `pm1`, `pm25`, `um003`, `temperature`, `relativehumidity`).
- Jam yang hilang tetap dibuat sebagai baris kosong lewat grid jam lengkap per lokasi. Nilainya tidak diisi atau dikarang.
- PM2.5 bernilai 0 dianggap error sensor dan diubah menjadi kosong.
- Pencilan dihitung dengan aturan IQR tetapi dipertahankan, karena bisa mencerminkan kejadian polusi nyata.
- Bulan dan jam pada visualisasi memakai waktu lokal Malaysia (UTC+8).

### Isi notebook persiapan data (`Kelompok07_Persiapan_Data.ipynb`)
- Memeriksa jarak antar baris harus tepat 1 jam, supaya lag satu baris berarti satu jam sebelumnya.
- **Label** dari PM2.5 jam t (EPA, tingkat 0-4 yang muncul di data): 0 Baik, 1 Sedang, 2 Tidak sehat bagi kelompok sensitif, 3 Tidak sehat, 4 Sangat tidak sehat. Parquet menyimpan label ini apa adanya (5 tingkat); penggabungan kelas dilakukan di notebook prototipe.
- **Fitur (11):** `pm25_lag1`, `pm25_lag2`, `pm25_lag3`, `pm25_ma3`, `pm1_lag1`, `um003_lag1`, `temperature_lag1`, `relativehumidity_lag1`, `jam_sin`, `jam_cos`, `is_ttdi`.
- PM2.5 jam yang sama tidak dipakai sebagai fitur untuk mencegah data leakage.
- Baris yang masih memiliki nilai kosong pada fitur atau label dibuang.

### Isi notebook prototipe (`Kelompok07_Minggu10_Prototipe_MLlib.ipynb`)
- **Penggabungan kelas:** label 3 dan 4 digabung menjadi kelas 3, sehingga ada 4 kelas:

  | Kelas | Nama | PM2.5 (µg/m³) |
  |---|---|---|
  | 0 | Baik | <= 9,0 |
  | 1 | Sedang | 9,1 - 35,4 |
  | 2 | Tidak sehat bagi kelompok sensitif | 35,5 - 55,4 |
  | 3 | Tidak sehat atau lebih buruk | > 55,4 |

- **Split berdasarkan waktu:** latih Jan-Agu 2026 (10.487 baris), uji Sep-Okt 2026 (2.648 baris). Tidak diacak, karena model harus meramalkan jam yang lebih baru daripada data latihnya.
- **Sebaran kelas** (latih / uji): kelas 0 = 3.080 / 312, kelas 1 = 4.492 / 707, kelas 2 = 2.502 / 688, kelas 3 = 413 / 941. Kelas 3 jauh lebih banyak di data uji (musim jerebu Sep-Okt) daripada di data latih.
- **Bobot kelas** lewat `weightCol`, dilunakkan dari rumus *balanced* penuh: akar dari `jumlah_baris_latih / (jumlah_kelas x jumlah_baris_kelas_itu)`, dengan batas atas 5. Nilai acuan: 0 = 0,92, 1 = 0,76, 2 = 1,02, 3 = 2,52. Dengan 5 kelas, bobot *balanced* penuh untuk kelas 4 mencapai 174,78 (dari 12 baris), yang membuat model terlalu sering menebak kelas 4.
- **Pipeline MLlib:** `VectorAssembler`, `StandardScaler` (dihitung dari data latih saja), lalu `LogisticRegression` (multinomial) atau `OneVsRest(LinearSVC)`. Parameter model memakai nilai default.
- **Evaluasi:** accuracy, precision, recall, dan F1 berbobot, macro-F1, confusion matrix, metrik per kelas, akurasi per lokasi, dan analisis kesalahan. Hasilnya diekspor sebagai CSV untuk dasbor.

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `docker-compose.yml` | Lingkungan: HDFS (namenode, datanode) dan Jupyter + Spark |
| Notebook Colab (tautan, bukan berkas repo) | Pengambilan data dari OpenAQ API: [buka di Colab](https://colab.research.google.com/drive/1TK611T_v8gNNiQuSeG8iJbGastB3FhnA?usp=sharing) |
| `data/GabunganDataset_BigData.csv` | Data mentah gabungan dari OpenAQ API (format long, 71.655 baris). Satu-satunya CSV yang wajib diunggah ke HDFS |
| `data/GabunganDataset_BigData_eda.csv` | Salinan lokal hasil EDA, hanya untuk dilihat (dibuat ulang setiap EDA dijalankan) |
| `data/GabunganDataset_BigData_ready.csv` | Salinan lokal data akhir berisi label dan fitur, dibuat notebook persiapan data (arsip) |
| `notebooks/Kelompok07_eda.ipynb` | EDA dan pembersihan data dengan PySpark |
| `notebooks/Kelompok07_Persiapan_Data.ipynb` | Label AQI, fitur lag, fitur jam, simpan Parquet ke HDFS |
| `notebooks/Kelompok07_Minggu10_Prototipe_MLlib.ipynb` | Pipeline MLlib, latih, evaluasi, analisis kesalahan, ekspor hasil |
| `notebooks/hasil_eda/` | Gambar hasil EDA (`eda_*.png`) |
| `notebooks/confusion_matrix_*.png` | Gambar confusion matrix data uji |

## Prasyarat
| Kebutuhan | Keterangan |
|---|---|
| Sistem operasi | Windows 10/11 (diuji), macOS, atau Linux |
| RAM | Minimal 8 GB (disarankan 16 GB atau lebih). Diuji pada PC 32 GB |
| Ruang disk | Sekitar 10 GB kosong (image Docker, terutama Jupyter + Spark, berukuran besar) |
| Virtualisasi | Aktif di BIOS (umumnya sudah aktif) |
| Perangkat lunak | Docker Desktop (Windows/macOS) atau Docker Engine + plugin Compose (Linux) |
| Internet | Diperlukan saat pertama kali menjalankan untuk mengunduh image (sekitar 10-30 menit) |

## Versi lingkungan
| Komponen | Versi | Keterangan |
|---|---|---|
| Apache Spark (PySpark) | 4.2.1 | Mode lokal di dalam container Jupyter. Dicetak `spark.version` di tiap notebook |
| Python | 3.13.18 | Kernel "Python 3 (ipykernel)" pada container Jupyter |
| Hadoop (HDFS) | 3.2.1 | Image `bde2020/hadoop-namenode` dan `bde2020/hadoop-datanode` tag `2.0.0-hadoop3.2.1-java8` |
| Java (container HDFS) | 8 | Dari tag image HDFS di atas |
| Jupyter + Spark | `quay.io/jupyter/pyspark-notebook:latest` | Tag `latest` tidak dikunci, sehingga versi pustaka bisa berubah jika image diunduh ulang |
| Konfigurasi Spark | `spark.sql.session.timeZone=UTC` | Notebook prototipe juga memakai `spark.sql.shuffle.partitions=8` |
| Docker dan Docker Compose | Sesuai komputer masing-masing | Cek dengan `docker --version` dan `docker compose version` |

Versi `numpy`, `pandas`, `matplotlib`, dan Java di container Jupyter mengikuti image Jupyter. Untuk melihat versi persisnya pada komputer Anda:
```
docker exec jupyter python -c "import sys, numpy, pandas, matplotlib, pyspark; print('Python', sys.version.split()[0]); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('matplotlib', matplotlib.__version__); print('pyspark', pyspark.__version__)"
docker exec jupyter java -version
docker exec namenode hdfs version
```
Supaya hasil bisa diulang dengan lingkungan yang sama, catat keluaran perintah di atas, atau ganti `latest` pada `docker-compose.yml` dengan tag tertentu. Digest image yang sedang dipakai bisa dilihat dengan `docker images --digests`.

## Setup lingkungan

### 1. Pasang Docker
- **Windows:** unduh Docker Desktop dari docker.com, pasang dengan opsi **WSL 2** tercentang, restart jika diminta, lalu buka Docker Desktop dan tunggu status "Engine running" (ikon hijau).
- **macOS:** pasang Docker Desktop sesuai chip (Apple Silicon atau Intel). Pada Apple Silicon, image HDFS berjalan lewat emulasi sehingga lebih lambat.
- **Linux:** pasang Docker Engine dan plugin Compose lewat panduan resmi distribusi masing-masing.

Cek pemasangan di terminal (PowerShell di Windows):
```
docker --version
docker compose version
```
Kedua perintah harus menampilkan nomor versi.

### 2. Siapkan folder proyek
Kloning atau unduh repositori ini. Di Windows, letakkan di folder biasa (contoh `C:\aqi-bigdata`), **hindari** folder yang disinkronkan OneDrive karena sering bermasalah saat disambungkan ke container. Jika path mengandung spasi, pakai tanda kutip saat `cd`:
```
cd "D:\ITERA\Big Data\tubes\aqi-bigdata"
```
Struktur yang diharapkan:
```
aqi-bigdata/
  docker-compose.yml
  data/        (CSV)
  notebooks/   (tiga notebook)
```
Pastikan nama file persis `docker-compose.yml` (bukan `.txt`).

### 3. Konfigurasi `docker-compose.yml`
```yaml
services:
  namenode:
    image: bde2020/hadoop-namenode:2.0.0-hadoop3.2.1-java8
    container_name: namenode
    environment:
      - CLUSTER_NAME=aqi
      - CORE_CONF_fs_defaultFS=hdfs://namenode:9000
      - CORE_CONF_hadoop_http_staticuser_user=root
      - HDFS_CONF_dfs_replication=1
    ports:
      - "9870:9870"
      - "9000:9000"
    volumes:
      - namenode_data:/hadoop/dfs/name
      - ./data:/data

  datanode:
    image: bde2020/hadoop-datanode:2.0.0-hadoop3.2.1-java8
    container_name: datanode
    environment:
      - CORE_CONF_fs_defaultFS=hdfs://namenode:9000
      - HDFS_CONF_dfs_replication=1
    depends_on:
      - namenode
    volumes:
      - datanode_data:/hadoop/dfs/data

  jupyter:
    image: quay.io/jupyter/pyspark-notebook:latest
    container_name: jupyter
    ports:
      - "8888:8888"
    environment:
      - JUPYTER_TOKEN=kelompok07
    volumes:
      - ./notebooks:/home/jovyan/work
      - ./data:/home/jovyan/data
    depends_on:
      - namenode

volumes:
  namenode_data:
  datanode_data:
```

Penjelasan komponen:

| Container | Fungsi | Port di komputer |
|---|---|---|
| `namenode` | Pengelola metadata HDFS. Folder `./data` terpasang sebagai `/data` agar CSV mentah mudah diunggah | 9870 (antarmuka web), 9000 (HDFS) |
| `datanode` | Penyimpan blok data HDFS. Replikasi diatur 1 karena hanya ada satu datanode | - |
| `jupyter` | Jupyter Lab + Spark (mode lokal). Folder `./notebooks` terpasang sebagai `/home/jovyan/work` dan `./data` sebagai `/home/jovyan/data` | 8888 |

Data HDFS disimpan di *volume* Docker (`namenode_data`, `datanode_data`), sehingga tetap ada setelah container dimatikan.

### 4. Jalankan container
Di folder proyek:
```
docker compose up -d
docker compose ps
```
Pertama kali akan mengunduh beberapa GB image. Setelah selesai, `docker compose ps` harus menampilkan **3 container** (`namenode`, `datanode`, `jupyter`) berstatus `running`/`Up`. Tunggu sekitar 30 detik agar HDFS siap.

### 5. Verifikasi HDFS dan Jupyter
- **HDFS:** buka `http://localhost:9870`, menu *Datanodes*. Harus terlihat **1 datanode** aktif.
- **Jupyter:** buka `http://localhost:8888`, masukkan token `kelompok07`. Folder `work` berisi notebook, folder `data` berisi CSV.

### 6. Siapkan HDFS dan unggah data mentah
```
docker exec namenode hdfs dfs -mkdir -p /openaq/raw
docker exec namenode hdfs dfs -mkdir -p /openaq/clean
docker exec namenode hdfs dfs -chmod -R 777 /openaq
docker exec namenode hdfs dfs -put -f /data/GabunganDataset_BigData.csv /openaq/raw/
docker exec namenode hdfs dfs -ls /openaq/raw
```
Perintah terakhir harus menampilkan file `GabunganDataset_BigData.csv`. Perintah `chmod 777` wajib, karena Jupyter berjalan sebagai user berbeda dari `root` dan perlu izin tulis untuk menyimpan hasil olahan dan model.

Langkah ini **hanya dilakukan sekali** untuk data mentah. Hasil EDA tidak perlu diunggah manual, karena notebook EDA menyimpannya sendiri ke HDFS.

Struktur HDFS yang dipakai proyek:

| Jalur HDFS | Isi | Dibuat oleh |
|---|---|---|
| `/openaq/raw/GabunganDataset_BigData.csv` | CSV mentah, format long | Langkah 6 (manual) |
| `/openaq/clean/eda_wide` | Data wide hasil EDA (folder berisi satu `part-*.csv` dan `_SUCCESS`) | Notebook EDA |
| `/openaq/clean/aqi_fitur` | Parquet berisi label AQI dan fitur | Notebook persiapan data |
| `/openaq/models/lr`, `/openaq/models/svm` | Model MLlib terlatih | Notebook prototipe |

Spark di dalam container Jupyter membaca HDFS lewat alamat `hdfs://namenode:9000/...`. Hasil Spark di HDFS berupa **folder**, bukan satu file, dan `spark.read` bisa membaca folder itu langsung.

## Menjalankan notebook
1. Buka Jupyter di `http://localhost:8888` dan masuk ke folder `work`.
2. Jalankan berurutan. Untuk tiap notebook pilih *Kernel -> Restart Kernel and Run All Cells*:
   1. `Kelompok07_eda.ipynb`: membaca CSV mentah dari HDFS, membersihkan dan mengubah ke format wide, menyimpan hasilnya ke HDFS (`/openaq/clean/eda_wide`) dan ke CSV lokal, lalu membuat 5 gambar di `notebooks/hasil_eda/`.
   2. `Kelompok07_Persiapan_Data.ipynb`: membaca `/openaq/clean/eda_wide` dari HDFS, membuat label dan fitur, lalu menyimpan Parquet di `/openaq/clean/aqi_fitur` (13.135 baris).
   3. `Kelompok07_Minggu10_Prototipe_MLlib.ipynb`: menggabungkan kelas 3 dan 4, melatih model 4 kelas, mengevaluasi, dan membuat `confusion_matrix_*.png` di folder `notebooks`.
3. Cek hasil di HDFS:
   ```
   docker exec namenode hdfs dfs -ls /openaq/raw
   docker exec namenode hdfs dfs -ls /openaq/clean/eda_wide
   docker exec namenode hdfs dfs -ls /openaq/clean/aqi_fitur
   docker exec namenode hdfs dfs -ls /openaq/models
   ```

## Menyalakan dan mematikan lagi (tanpa setup ulang)
Menyalakan kembali (data HDFS tetap ada):
```
cd "D:\ITERA\Big Data\tubes\aqi-bigdata"
docker compose up -d
docker compose ps
docker exec namenode hdfs dfs -ls /openaq/raw
```
Mematikan:
```
docker compose stop
```
Container tidak menyala sendiri setelah komputer dimatikan, jadi `docker compose up -d` perlu dijalankan lagi.

**Hindari** `docker compose down -v` dan fitur *Clean / Purge data* di Docker Desktop: keduanya menghapus volume sehingga data HDFS hilang. Perintah `docker compose down` tanpa `-v` aman (volume tetap ada).

**Mengulang dari nol (menghapus semua data HDFS):**
```
docker compose down -v
docker compose up -d
```
lalu ulangi langkah 6 dan jalankan ketiga notebook berurutan.

## Pemecahan masalah
| Masalah | Penyebab dan solusi |
|---|---|
| `docker` tidak dikenali | Docker Desktop belum terpasang atau belum berjalan. Buka Docker Desktop dan tunggu status "Engine running" |
| `docker compose up` gagal karena port dipakai | Port 8888, 9870, atau 9000 sudah dipakai program lain. Ubah angka sebelah kiri pada `ports` (misalnya `"8889:8888"`) lalu buka alamat dengan port baru |
| `docker compose` tidak menemukan file | Terminal belum berada di folder yang berisi `docker-compose.yml`, atau nama file salah (`.txt`) |
| Datanode tidak muncul di `localhost:9870` | Tunggu 1 menit, lalu `docker compose restart datanode` |
| Pesan "safe mode" saat membaca HDFS | Tunggu 1 menit. Jika masih muncul: `docker exec namenode hdfs dfsadmin -safemode leave` |
| `Permission denied` saat menyimpan hasil atau model | Izin belum diatur. Jalankan `docker exec namenode hdfs dfs -chmod -R 777 /openaq` |
| `Connection refused` ke `namenode:9000` di notebook | Container belum aktif. Cek `docker compose ps` dan jalankan `docker compose up -d` |
| `hdfs dfs -ls /openaq/raw` kosong atau folder tidak ada | CSV mentah belum diunggah, atau folder `data` kosong. Isi folder `data`, lalu ulangi langkah 6 |
| Notebook EDA error `Path does not exist` untuk `GabunganDataset_BigData.csv` | CSV mentah belum ada di HDFS. Jalankan langkah 6 lebih dulu |
| Notebook persiapan data error `Path does not exist` untuk `/openaq/clean/eda_wide` | Notebook EDA belum dijalankan sampai selesai. Jalankan EDA dulu, lalu cek dengan `hdfs dfs -ls /openaq/clean/eda_wide` |
| Notebook EDA menyimpan CSV lokal ke folder notebook, bukan `data/` | Folder `/home/jovyan/data` tidak bisa ditulis, sehingga notebook memakai folder notebook. Ini tidak memengaruhi pipeline, karena tahap berikutnya membaca dari HDFS |
| Jupyter tidak bisa dibuka | Pastikan container `jupyter` berstatus `Up`, dan token yang dimasukkan `kelompok07` |
| Lambat atau container mati sendiri | RAM Docker kurang. Pada Windows (WSL2) tutup program berat, atau atur batas memori WSL lewat file `.wslconfig` |
| Folder proyek di OneDrive bermasalah | Pindahkan folder proyek ke lokasi yang tidak disinkronkan (misalnya `C:\aqi-bigdata`) |
| Confusion matrix atau metrik masih menampilkan kelas 4 yang kosong | Sel lama masih ada di memori kernel, atau data latih masih berlabel 5 kelas. Jalankan *Restart Kernel and Run All Cells*, lalu pastikan `train.groupBy("label").count()` hanya menampilkan label 0 sampai 3 |
| Hasil evaluasi aneh atau error setelah jumlah kelas diubah | Model lama (5 kelas) masih tersimpan di `/openaq/models` dan ikut termuat. Jalankan sel pelatihan dan penyimpanan model lagi agar model 4 kelas menimpanya |

## Ringkasan hasil (data uji, Sep-Okt 2026)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 0,873 | 0,867 |
| SVM linear (OvR LinearSVC) | 0,758 | 0,745 |

Klasifikasi 4 kelas (kelas 3 dan 4 digabung). Split berdasarkan waktu (latih Jan-Agu, uji Sep-Okt), parameter default, bobot kelas yang dilunakkan lewat `weightCol` (akar dari bobot *balanced*, batas atas 5).
Analisis kesalahan ada di bagian akhir notebook prototipe.