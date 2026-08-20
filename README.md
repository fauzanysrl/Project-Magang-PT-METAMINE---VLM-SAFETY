# Project-Magang-PT-METAMINE---VLM-SAFETY

## Deskripsi Singkat
Sistem deteksi kepatuhan Alat Pelindung Diri (APD) pada area konstruksi/pertambangan berbasis Computer Vision. Menggabungkan:

- **YOLOv8** – deteksi objek APD (custom-trained) & kendaraan (COCO)
- **ByteTrack** – pelacakan pekerja antar-frame video CCTV (Track ID persisten)
- **Spatial Association** – menghubungkan deteksi APD ke individu Person berdasarkan posisi bounding box
- **EasyOCR** – pembacaan identitas (nomor/nametag) dari rompi atau helm
- **Export otomatis ke Excel** – rekap kepatuhan & pelanggaran K3
- **Dashboard Interaktif Streamlit** – UI monitoring real-time untuk gambar, video, dan riwayat deteksi

Tujuan utama: mempermudah monitoring keselamatan kerja (K3) secara otomatis sehingga manajemen lapangan dapat mengambil tindakan cepat bila ada pelanggaran.

## Sumber Dataset
Dataset yang dipakai berasal dari Kaggle – "Construction Site Safety Image Dataset (Roboflow)" oleh Snehil Sanyal.

📎 Link: https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow/code

- Train: 2.605 gambar
- Validasi: 114 gambar
- Test: 82 gambar
- 10 kelas APD yang dideteksi (Hardhat, NO-Hardhat, Safety Vest, NO-Safety Vest, Mask, NO-Mask, Person, dll)

Dataset telah melalui proses EDA & validasi (cek duplikasi, distribusi kelas, potensi data leakage) sebelum training.

## Alur Sistem / Arsitektur End-to-End

| Tahap | Penjelasan | Tujuan |
|---|---|---|
| 1. EDA & Validasi Dataset | Analisis statistik, visualisasi, pembersihan duplikat, pemeriksaan distribusi kelas | Menjamin kualitas data sebelum training |
| 2. Training Model YOLOv8 | Pelatihan di Google Colab dengan GPU (100 epoch) | Menghasilkan model deteksi APD yang akurat |
| 3. Evaluasi Metrik | Confusion matrix, Precision-Recall curve, mAP | Mengukur performa model secara kuantitatif |
| 4. Inferensi (Gambar & Video) | Pengujian model pada data baru | Verifikasi deteksi di kondisi lapangan |
| 5. Video Tracking (ByteTrack) | Melacak pekerja secara persisten antar-frame video CCTV | Mengidentifikasi pergerakan pekerja secara kontinu |
| 6. Spatial Association & Safety Evaluation | Mengaitkan APD ke Person berdasarkan posisi bbox, lalu klasifikasi PELANGGARAN/SAFETY/TIDAK DIPASTIKAN | Menentukan status kepatuhan tiap individu secara akurat |
| 7. EasyOCR | Membaca teks/nomor identitas dari rompi atau helm | Menautkan deteksi APD dengan identitas individu |
| 8. Export Laporan Excel | Menyusun ringkasan kepatuhan & pelanggaran ke `.xlsx` | Memudahkan penyimpanan & analisis laporan K3 |
| 9. Dashboard Streamlit | Monitoring real-time: deteksi gambar/video, statistik, riwayat, deteksi plat kendaraan | Antarmuka lengkap untuk pengguna akhir/pengawas lapangan |

## Dashboard: `vlm_safety_dashboard.py`

Dashboard utama project ini memiliki 6 tab:
- **Dashboard** – ringkasan statistik & monitoring real-time
- **Image** – deteksi APD pada gambar tunggal
- **Video** – deteksi + tracking APD pada video
- **History** – riwayat deteksi dengan export ke CSV
- **Plat** – deteksi kendaraan/alat berat (dual model: COCO + custom safety model)
- **Info** – informasi tambahan project

**Fitur unggulan:**
- **Spatial Association** — memastikan setiap APD terdeteksi terhubung ke Person yang benar (bukan deteksi flat/acak)
- **Safety Evaluation Logic** — otomatis mengklasifikasikan tiap orang: 🔴 PELANGGARAN / 🟢 SAFETY / 🟡 TIDAK DAPAT DIPASTIKAN
- **Video Tracking Persisten** — Track ID konsisten antar-frame untuk statistik orang unik
- **Dual Model Pipeline** — gabungan model COCO (kendaraan umum) + model custom APD untuk cakupan deteksi lebih luas di area tambang
- **Video Optimization** — frame skip, resolusi adaptif, re-encode H.264 via ffmpeg untuk performa lebih baik

## Struktur Folder Project


## Tutorial Cara Menjalankan Project

### Prasyarat
- Python 3.9+ (disarankan 3.10)
- Install dependensi:
```bash
pip install -r requirements.txt
```

### Jalankan Notebook (Training & Eksperimen)
```bash
jupyter notebook __notebook__.ipynb
```

### Jalankan Dashboard Streamlit
```bash
streamlit run vlm_safety_dashboard.py
```
Dashboard akan tersedia di `http://localhost:8501`

### Jalankan Script Modular Secara Terpisah
Path input/output sudah diatur di dalam masing-masing script, jalankan langsung:
```bash
python modules/tracker_engine.py     # Video Tracking
python modules/ocr_engine.py         # OCR (jika dijalankan mandiri)
python modules/report_exporter.py    # Export Excel
```

## Tech Stack
- YOLOv8 / Ultralytics – deteksi objek
- ByteTrack – multi-object tracking
- EasyOCR – OCR teks
- Streamlit – UI web interaktif
- OpenCV – manipulasi gambar & video
- Pandas & OpenPyXL – pengolahan data & ekspor ke Excel
- FFmpeg – re-encoding video
- Python 3.9+
