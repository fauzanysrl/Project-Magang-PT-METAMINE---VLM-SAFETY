# Project-Magang-PT-METAMINE---VLM-SAFETY

## Deskripsi Singkat
Sistem deteksi kepatuhan Alat Pelindung Diri (APD) pada area konstruksi/pertambangan berbasis Computer Vision. Menggabungkan:

- **YOLOv8** – deteksi objek APD
- **ByteTrack** – pelacakan pekerja antar-frame video CCTV
- **EasyOCR** – pembacaan identitas (nomor/nametag) dari rompi atau helm
- **Export otomatis ke Excel** – rekap kepatuhan & pelanggaran K3
- **Dashboard Interaktif Streamlit** – UI untuk upload gambar/video dan menampilkan hasil real-time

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
| 6. EasyOCR | Membaca teks/nomor identitas dari rompi atau helm | Menautkan deteksi APD dengan identitas individu |
| 7. Export Laporan Excel | Menyusun ringkasan kepatuhan & pelanggaran ke `.xlsx` | Memudahkan penyimpanan & analisis laporan K3 |
| 8. Dashboard Streamlit | UI upload gambar/video, menampilkan hasil deteksi real-time | Pengalaman pengguna yang mudah dan visual |

## Struktur Folder Project

Project-Magang-PT-METAMINE---VLM-SAFETY/
├─ modules/
│ ├─ tracker_engine.py # Modul 1: Video Tracking (ByteTrack + YOLOv8)
│ ├─ ocr_engine.py # Modul 2: EasyOCR + Majority Voting
│ └─ report_exporter.py # Modul 3: Export Laporan Excel
├─ outputs/
│ ├─ tracked_videos/ # Video hasil tracking
│ ├─ ocr_crops/ # Sampel crop ROI untuk OCR
│ └─ reports/ # File Excel hasil rekap K3
├─ results_colab_100e/ # Model YOLOv8 hasil training Colab (best.pt, metrik evaluasi)
├─ notebook.ipynb # Notebook utama end-to-end (EDA s.d. Bab 12)
├─ vlm_safety_dashboard.py # Streamlit UI utama ⚠️ (atau streamlit_app.py?)
├─ requirements.txt
├─ README.md
└─ ...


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
- Python 3.9+
