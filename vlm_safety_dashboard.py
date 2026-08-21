import glob
import io
import json
import os
import re
import string
import tempfile
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

import cv2 as cv
import easyocr
import numpy as np
import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="VLM Safety - Mining Site Monitoring Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# Initialize Session State for History
if 'detection_history' not in st.session_state:
    st.session_state.detection_history = []
if 'video_stats' not in st.session_state:
    st.session_state.video_stats = None

# folder kerja - path absolut berbasis C:/VLM Safety/
OUTPUT_DIR = "C:/VLM Safety/outputs/streamlit"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Class IDs kendaraan COCO (Car=2, Motorcycle=3, Bus=5, Truck=7)
COCO_VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
# Class IDs kendaraan / alat berat dari Custom Safety Model (Machinery=8, Vehicle=9)
SAFETY_VEHICLE_CLASSES = {8: "Machinery (Alat Berat)", 9: "Vehicle (Kendaraan)"}


# =========================================================
# FUNGSI-FUNGSI PIPELINE & SAFETY LOGIC
# =========================================================
def get_device():
    """Cek ketersediaan GPU."""
    if torch.cuda.is_available():
        return 0, torch.cuda.get_device_name(0)
    return "cpu", None


def find_available_weights(root_dir):
    """
    Cari semua file 'best.pt' secara REKURSIF di folder manapun yang dipilih user.
    """
    if not root_dir or not os.path.isdir(root_dir):
        return []
    weight_files = sorted(
        glob.glob(os.path.join(root_dir, "**", "best.pt"), recursive=True),
        key=os.path.getmtime,
        reverse=True,
    )
    return weight_files


@st.cache_resource(show_spinner="Memuat model YOLOv8 Safety...")
def load_safety_model(weights_path):
    """Load model custom YOLOv8 APD/Safety."""
    return YOLO(weights_path)


@st.cache_resource(show_spinner="Memuat model YOLOv8 COCO...")
def load_coco_model():
    """Load model YOLOv8 COCO pretrained (dipakai khusus di tab Plat Kendaraan)."""
    return YOLO("yolov8s.pt")


@st.cache_resource(show_spinner="Memuat EasyOCR...")
def load_easyocr_reader(device):
    """Load EasyOCR reader."""
    return easyocr.Reader(["en"], gpu=(device != "cpu"))


def evaluate_person_safety(person_apds):
    """
    Menentukan status K3/Safety untuk SATU ORANG (Person).
    person_apds: list of class_name dari APD yang terasosiasi dengan orang tersebut.
    """
    detected_set = set(person_apds)
    violations = [c for c in ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"] if c in detected_set]
    compliant_apds = [c for c in ["Hardhat", "Safety Vest", "Mask"] if c in detected_set]

    if violations:
        return {
            "status": "PELANGGARAN",
            "color": "red",
            "icon": "🔴",
            "reason": f"Pelanggaran: {', '.join(violations)}",
        }
    elif compliant_apds:
        # Asumsikan jika ada APD dan tidak ada pelanggaran yang dideteksi secara eksplisit, maka SAFETY.
        # Atau bisa disyaratkan minimal Hardhat dan Vest. Kita pakai yang sederhana dulu: ada APD = Safety.
        return {
            "status": "SAFETY",
            "color": "green",
            "icon": "🟢",
            "reason": f"Mematuhi APD ({', '.join(compliant_apds)})",
        }
    else:
        return {
            "status": "TIDAK DAPAT DIPASTIKAN",
            "color": "orange",
            "icon": "🟡",
            "reason": "Atribut APD tidak cukup terdeteksi",
        }


def get_center_point(bbox):
    """Menghitung titik tengah (x, y) dari bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def is_point_inside_box(point, bbox):
    """Mengecek apakah titik (x,y) berada di dalam bounding box."""
    x, y = point
    x1, y1, x2, y2 = bbox
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def associate_and_evaluate_image(detections_list):
    """
    Melakukan spatial association untuk frame tunggal/gambar.
    """
    persons = []
    apds = []

    for d in detections_list:
        if d['class_name'] == 'Person':
            persons.append(d)
        elif d['class_name'] in ["Hardhat", "Safety Vest", "Mask", "NO-Hardhat", "NO-Safety Vest", "NO-Mask"]:
            apds.append(d)

    person_results = []
    
    for i, p in enumerate(persons):
        p_bbox = p['bbox']
        associated_apds = []
        associated_apd_classes = []
        
        for apd in apds:
            apd_center = get_center_point(apd['bbox'])
            # Cek apakah center APD ada di dalam box Person
            if is_point_inside_box(apd_center, p_bbox):
                associated_apds.append(apd)
                associated_apd_classes.append(apd['class_name'])
        
        safety_eval = evaluate_person_safety(associated_apd_classes)
        person_results.append({
            "person_id": f"Person #{i+1}",
            "bbox": p_bbox,
            "confidence": p['confidence'],
            "associated_apds": associated_apd_classes,
            "status": safety_eval['status'],
            "icon": safety_eval['icon'],
            "reason": safety_eval['reason']
        })
        
    return person_results


def associate_and_evaluate_video(detections_list):
    """
    Melakukan spatial association untuk frame tunggal video yang memiliki track_id.
    """
    persons = []
    apds = []

    for d in detections_list:
        if d['class_name'] == 'Person':
            persons.append(d)
        elif d['class_name'] in ["Hardhat", "Safety Vest", "Mask", "NO-Hardhat", "NO-Safety Vest", "NO-Mask"]:
            apds.append(d)

    person_results = []
    
    for p in persons:
        p_bbox = p['bbox']
        associated_apds = []
        associated_apd_classes = []
        
        for apd in apds:
            apd_center = get_center_point(apd['bbox'])
            if is_point_inside_box(apd_center, p_bbox):
                associated_apds.append(apd)
                associated_apd_classes.append(apd['class_name'])
        
        safety_eval = evaluate_person_safety(associated_apd_classes)
        # Gunakan track_id jika ada, jika None beri fallback
        tid = p.get('track_id', None)
        person_id_str = f"ID {int(tid)}" if tid is not None else "Person (No ID)"
        
        person_results.append({
            "frame_number": p.get('frame_number', 0),
            "track_id": tid,
            "person_id": person_id_str,
            "bbox": p_bbox,
            "confidence": p['confidence'],
            "associated_apds": associated_apd_classes,
            "status": safety_eval['status'],
            "icon": safety_eval['icon'],
            "reason": safety_eval['reason']
        })
        
    return person_results


# =========================================================
# HELPER OCR & DETEKSI KENDARAAN / ALAT BERAT
# =========================================================
def extract_vehicle_boxes(frame, coco_model, safety_model, conf_thresh=0.25):
    """
    Mendeteksi kendaraan & alat berat (car, motorcycle, bus, truck, machinery, vehicle).
    Menggabungkan deteksi dari COCO model dan Custom Safety Model.
    """
    vehicles = []

    # 1. Deteksi via COCO Model (Pretrained)
    try:
        coco_res = coco_model(frame, conf=conf_thresh, verbose=False)[0]
        if coco_res.boxes is not None and len(coco_res.boxes) > 0:
            for box in coco_res.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                if cls_id in COCO_VEHICLE_CLASSES and conf >= conf_thresh:
                    xyxy = [int(round(c)) for c in box.xyxy[0].tolist()]
                    vehicles.append({
                        "class_name": COCO_VEHICLE_CLASSES[cls_id],
                        "confidence": conf,
                        "bbox": xyxy,
                        "source": "COCO",
                    })
    except Exception:
        pass

    # 2. Deteksi via Custom Safety Model (machinery & vehicle)
    if safety_model is not None:
        try:
            safety_res = safety_model(frame, conf=conf_thresh, verbose=False)[0]
            if safety_res.boxes is not None and len(safety_res.boxes) > 0:
                for box in safety_res.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    if cls_id in SAFETY_VEHICLE_CLASSES and conf >= conf_thresh:
                        xyxy = [int(round(c)) for c in box.xyxy[0].tolist()]
                        vehicles.append({
                            "class_name": SAFETY_VEHICLE_CLASSES[cls_id],
                            "confidence": conf,
                            "bbox": xyxy,
                            "source": "Safety Model",
                        })
        except Exception:
            pass

    return vehicles



# =========================================================
# SIDEBAR — PENGATURAN MODEL
# =========================================================
st.sidebar.title("⚙️ Status Sistem")

device, gpu_name = get_device()
if device != "cpu":
    st.sidebar.info(f"🟢 GPU Active: {gpu_name}")
else:
    st.sidebar.warning("🟡 CPU Active (Lambat)")

st.sidebar.markdown("### Model Safety")
# Hardcode path for simplicity in UI, but keep the function working
model_root = "C:/VLM Safety/results_colab_100e"
weight_options = find_available_weights(model_root)

if not weight_options:
    st.sidebar.error(f"❌ Model tidak ditemukan di {model_root}")
    st.stop()

selected_weights = st.sidebar.selectbox(
    "Versi Model (best.pt)",
    options=weight_options,
    format_func=lambda p: os.path.basename(os.path.dirname(os.path.dirname(p))),
    help="Pilih iterasi model YOLO Custom Safety.",
)
st.sidebar.success("🟢 Model Loaded")

st.sidebar.markdown("### Parameter Deteksi")
confidence_threshold = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.1, max_value=0.9, value=0.5, step=0.05,
)

# Load model APD/Safety utama
safety_model = load_safety_model(selected_weights)
easyocr_reader = load_easyocr_reader(device)


# =========================================================
# HALAMAN UTAMA & STRUKTUR TAB
# =========================================================
st.title("🛡️ VLM Safety - Mining Site Monitoring Dashboard")
st.caption("Sistem Monitoring Safety Area Tambang & Deteksi K3 Pekerja / Alat Berat Operasional")

tab_dashboard, tab_image_safety, tab_video_safety, tab_history, tab_plate, tab_info = st.tabs([
    "📊 Monitoring Dashboard",
    "🛡️ Deteksi Gambar",
    "🎬 Deteksi Video",
    "📋 Riwayat Deteksi",
    "🚗 Deteksi Plat",
    "ℹ️ Info Model"
])


# ---------------------------------------------------------
# TAB 1: DETEKSI GAMBAR (SAFETY APD MURNI)
# ---------------------------------------------------------
with tab_image_safety:
    st.subheader("Upload Gambar Pengawasan Safety")
    uploaded_image = st.file_uploader(
        "Pilih file gambar (.jpg, .jpeg, .png)",
        type=["jpg", "jpeg", "png"],
        key="safety_image_uploader",
    )

    if uploaded_image is not None:
        file_bytes = np.frombuffer(uploaded_image.read(), np.uint8)
        original_frame = cv.imdecode(file_bytes, cv.IMREAD_COLOR)

        if st.button("🔍 Proses Deteksi Safety", key="process_safety_image_btn"):
            with st.spinner("Menjalankan model YOLO Safety..."):
                # Jalankan model.predict() langsung ke SELURUH GAMBAR tanpa filter vehicle
                results = safety_model.predict(
                    source=original_frame,
                    conf=confidence_threshold,
                    verbose=False
                )[0]

                # Visualisasi bounding box memakai plot() resmi YOLO (BGR format)
                annotated_bgr = results.plot()

                # Ekstrak semua objek terdeteksi & confidence
                detections_list = []
                detected_classes = []

                if results.boxes is not None and len(results.boxes) > 0:
                    for box in results.boxes:
                        cls_id = int(box.cls[0].item())
                        class_name = safety_model.names[cls_id]
                        conf = float(box.conf[0].item())
                        xyxy = box.xyxy[0].tolist()

                        detections_list.append({
                            "class_name": class_name,
                            "confidence": conf,
                            "confidence_str": f"confidence: {conf:.2f}",
                            "bbox": [round(c, 1) for c in xyxy],
                        })
                        detected_classes.append(class_name)

                # Urutkan dari confidence tertinggi
                detections_list.sort(key=lambda x: x["confidence"], reverse=True)

                # Evaluasi Status Safety Per Person dengan Spatial Association
                person_evals = associate_and_evaluate_image(detections_list)

                # Simpan ke history
                timestamp = datetime.now().strftime("%H:%M:%S")
                for p in person_evals:
                    st.session_state.detection_history.append({
                        "Time": timestamp,
                        "Source": "Image",
                        "Person ID": p['person_id'],
                        "Status": p['status'],
                        "APD": ", ".join(p['associated_apds']) if p['associated_apds'] else "-",
                        "Confidence": p['confidence']
                    })

            # Tampilkan Status per Person
            st.markdown("### Detail Safety Per Person")
            if person_evals:
                for p in person_evals:
                    if p['status'] == "PELANGGARAN":
                        st.error(f"**{p['person_id']}** | {p['icon']} {p['status']} — {p['reason']} (APD: {', '.join(p['associated_apds'])})")
                    elif p['status'] == "SAFETY":
                        st.success(f"**{p['person_id']}** | {p['icon']} {p['status']} — {p['reason']} (APD: {', '.join(p['associated_apds'])})")
                    else:
                        st.warning(f"**{p['person_id']}** | {p['icon']} {p['status']} — {p['reason']}")
            else:
                st.info("Tidak ada Person terdeteksi.")

            # Visualisasi Dual Panel
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Gambar Asli**")
                st.image(cv.cvtColor(original_frame, cv.COLOR_BGR2RGB), use_container_width=True)
            with col2:
                st.markdown("**Hasil Deteksi Safety (Bounding Boxes)**")
                st.image(cv.cvtColor(annotated_bgr, cv.COLOR_BGR2RGB), use_container_width=True)

            # Objek Terdeteksi & Confidence List
            st.markdown("### Semua Objek Terdeteksi (Raw YOLO)")
            if detections_list:
                df_display = pd.DataFrame(detections_list)[["class_name", "confidence", "bbox"]]
                st.dataframe(df_display, use_container_width=True)
            else:
                st.info("Tidak ada objek safety yang terdeteksi.")

            # Download Gambar Hasil
            success, buffer = cv.imencode(".jpg", annotated_bgr)
            if success:
                st.download_button(
                    "⬇️ Download Gambar Hasil Deteksi",
                    data=buffer.tobytes(),
                    file_name="hasil_deteksi_safety.jpg",
                    mime="image/jpeg",
                )
    else:
        st.info("Upload gambar terlebih dahulu untuk mulai deteksi safety APD.")


# ---------------------------------------------------------
# TAB 2: DETEKSI VIDEO (SAFETY APD MURNI)
# ---------------------------------------------------------
with tab_video_safety:
    st.subheader("Upload Video Pengawasan Safety Area Tambang")
    uploaded_video = st.file_uploader(
        "Pilih file video (.mp4)",
        type=["mp4"],
        key="safety_video_uploader",
    )

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        frame_skip = st.slider(
            "Frame Skip (Proses 1 dari N frame)",
            min_value=1, max_value=15, value=5, step=1,
            help="1 = Proses setiap frame (halus tapi lambat di CPU). 5 = Proses 1 dari tiap 5 frame (5x lebih cepat, direkomendasikan untuk CPU).",
            key="safety_video_frame_skip",
        )
    with col_opt2:
        resolution_choice = st.selectbox(
            "Resolusi Pemrosesan Video",
            options=["640px (Cepat - Rekomendasi CPU)", "960px (Sedang)", "Original"],
            index=0,
            help="Mengurangi resolusi frame secara signifikan mempercepat proses deteksi dan tracking pada CPU.",
            key="safety_video_resolution_choice",
        )

    res_map = {
        "640px (Cepat - Rekomendasi CPU)": 640,
        "960px (Sedang)": 960,
        "Original": None
    }
    target_max_width = res_map[resolution_choice]

    if uploaded_video is not None:
        if st.button("🔍 Proses Video Safety", key="process_safety_video_btn"):
            tmp_input = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp_input.write(uploaded_video.read())
            tmp_input.close()

            video = cv.VideoCapture(tmp_input.name)
            orig_frame_width = int(video.get(cv.CAP_PROP_FRAME_WIDTH))
            orig_frame_height = int(video.get(cv.CAP_PROP_FRAME_HEIGHT))
            fps = video.get(cv.CAP_PROP_FPS) or 20.0
            total_frames = int(video.get(cv.CAP_PROP_FRAME_COUNT))

            # Hitung resolusi output setelah resize
            if target_max_width and orig_frame_width > target_max_width:
                scale = target_max_width / orig_frame_width
                out_width = int(orig_frame_width * scale)
                out_height = int(orig_frame_height * scale)
            else:
                out_width = orig_frame_width
                out_height = orig_frame_height

            output_path_raw = os.path.join(OUTPUT_DIR, "processed_safety_video_raw.mp4")
            output_path = os.path.join(OUTPUT_DIR, "processed_safety_video.mp4")
            
            # Hapus file lama jika ada agar bersih
            for old_p in [output_path_raw, output_path]:
                if os.path.exists(old_p):
                    try:
                        os.remove(old_p)
                    except Exception:
                        pass

            fourcc = cv.VideoWriter_fourcc(*"mp4v")
            out_fps = max(1.0, fps / frame_skip)
            out = cv.VideoWriter(output_path_raw, fourcc, out_fps, (out_width, out_height))

            progress_bar = st.progress(0)
            status_text = st.empty()
            all_detections = []
            all_detected_classes = set()
            frame_idx = 0
            processed_count = 0
            start_time = time.time()

            while True:
                ret, frame = video.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    processed_count += 1
                    # Resize frame jika diperlukan untuk optimasi CPU
                    if (out_width, out_height) != (orig_frame_width, orig_frame_height):
                        proc_frame = cv.resize(frame, (out_width, out_height))
                    else:
                        proc_frame = frame

                    # Jalankan tracking Safety YOLO ke frame yang sudah dioptimasi
                    results = safety_model.track(
                        proc_frame,
                        persist=True,
                        conf=confidence_threshold,
                        imgsz=640,
                        verbose=False
                    )[0]

                    annotated_frame = results.plot()
                    out.write(annotated_frame)

                    frame_detections = []
                    if results.boxes is not None and len(results.boxes) > 0:
                        for box in results.boxes:
                            cls_id = int(box.cls[0].item())
                            class_name = safety_model.names[cls_id]
                            conf = float(box.conf[0].item())
                            track_id = int(box.id[0].item()) if box.id is not None else None
                            xyxy = box.xyxy[0].tolist()

                            all_detected_classes.add(class_name)
                            frame_detections.append({
                                "frame_number": frame_idx,
                                "track_id": track_id,
                                "class_name": class_name,
                                "confidence": round(conf, 3),
                                "bbox": [round(c, 1) for c in xyxy],
                            })
                    
                    if frame_detections:
                        frame_person_evals = associate_and_evaluate_video(frame_detections)
                        all_detections.extend(frame_person_evals)

                    if total_frames > 0:
                        elapsed_now = time.time() - start_time
                        proc_fps = processed_count / elapsed_now if elapsed_now > 0 else 0
                        remaining_frames = max(0, total_frames - frame_idx)
                        eta_sec = int(remaining_frames / (frame_skip * proc_fps)) if proc_fps > 0 else 0
                        pct = min(frame_idx / total_frames, 0.95)
                        progress_bar.progress(pct)
                        status_text.markdown(
                            f"⏳ **Memproses frame {frame_idx}/{total_frames}** ({int(pct * 100)}%) — "
                            f"Kecepatan: `{proc_fps:.1f} FPS` | Estimasi Sisa: `{eta_sec} dtk`"
                        )

                frame_idx += 1

            video.release()
            out.release()
            elapsed = time.time() - start_time

            # Re-encode ke H.264 (avc1) agar didukung penuh oleh browser HTML5 video player
            progress_bar.progress(0.98)
            status_text.markdown("🔄 **Mengonversi codec video ke H.264 (kompatibel web)...**")

            reencode_success = False
            try:
                import subprocess
                import shutil
                if shutil.which("ffmpeg"):
                    ffmpeg_cmd = [
                        "ffmpeg", "-y",
                        "-i", output_path_raw,
                        "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        output_path
                    ]
                    subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                        reencode_success = True
                        if os.path.exists(output_path_raw):
                            os.remove(output_path_raw)
            except Exception:
                pass

            if not reencode_success:
                import shutil
                shutil.move(output_path_raw, output_path)
                st.warning("⚠️ Codec H.264 ffmpeg tidak berhasil dikonversi. Menggunakan format raw.")

            progress_bar.progress(1.0)
            status_text.empty()

            st.success(f"✅ Video selesai diproses! ({processed_count} frame diproses dari total {frame_idx} frame dalam {elapsed:.1f} detik — Rata-rata: {processed_count / elapsed:.1f} FPS).")

            # Overall Safety Evaluation for Video berdasarkan Track ID unik
            st.markdown("### Ringkasan Statistik Video")
            
            if all_detections:
                # Aggregate per track_id
                track_history = defaultdict(list)
                for d in all_detections:
                    if d['track_id'] is not None:
                        track_history[d['track_id']].append(d)
                
                unique_persons_count = len(track_history)
                violation_count = 0
                safety_count = 0
                unknown_count = 0
                
                final_person_statuses = []
                
                for tid, history in track_history.items():
                    # Ambil status terakhir yang paling dominan atau status terakhir saja.
                    # Di sini kita ambil status pada frame terakhir di mana orang ini terdeteksi.
                    last_status = history[-1]['status']
                    last_apd = history[-1]['associated_apds']
                    
                    if last_status == "PELANGGARAN":
                        violation_count += 1
                    elif last_status == "SAFETY":
                        safety_count += 1
                    else:
                        unknown_count += 1
                        
                    final_person_statuses.append({
                        "Person ID": f"ID {int(tid)}",
                        "Final Status": last_status,
                        "Last Seen APD": ", ".join(last_apd) if last_apd else "-",
                        "Frames Tracked": len(history)
                    })
                
                # Simpan ke session state history (Hanya 1 entry per video, atau per unique person)
                timestamp = datetime.now().strftime("%H:%M:%S")
                for fps in final_person_statuses:
                    st.session_state.detection_history.append({
                        "Time": timestamp,
                        "Source": "Video",
                        "Person ID": fps['Person ID'],
                        "Status": fps['Final Status'],
                        "APD": fps['Last Seen APD'],
                        "Confidence": "-"
                    })
                
                # Simpan summary statistik ke session state
                st.session_state.video_stats = {
                    "Total Person (Unique)": unique_persons_count,
                    "SAFETY": safety_count,
                    "PELANGGARAN": violation_count,
                    "TIDAK DAPAT DIPASTIKAN": unknown_count
                }

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("👷 Total Person Unik", unique_persons_count)
                col2.metric("🟢 Safety", safety_count)
                col3.metric("🔴 Pelanggaran", violation_count)
                col4.metric("🟡 Tdk Dipastikan", unknown_count)
                
                st.markdown("#### Detail Status Per Person (Berdasarkan Track ID)")
                st.dataframe(pd.DataFrame(final_person_statuses), use_container_width=True)
                
            else:
                st.info("Tidak ada Person terdeteksi dalam video ini.")
                st.session_state.video_stats = None

            # Baca video sebagai bytes agar bisa diputar langsung di browser
            with open(output_path, "rb") as f:
                video_bytes = f.read()

            st.video(video_bytes)

            st.download_button(
                "⬇️ Download Video Hasil",
                data=video_bytes,
                file_name="hasil_deteksi_safety.mp4",
                mime="video/mp4",
            )

            st.markdown("### Log Deteksi per Frame Video")
            if all_detections:
                # Tampilkan data tracking mentah
                df_video_log = pd.DataFrame(all_detections)
                df_video_log = df_video_log[["frame_number", "person_id", "status", "associated_apds", "reason"]]
                st.dataframe(df_video_log, use_container_width=True)

                csv_bytes = df_video_log.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Log Frame CSV",
                    data=csv_bytes,
                    file_name="safety_video_frame_log.csv",
                    mime="text/csv",
                )
            else:
                st.info("Tidak ada objek safety terdeteksi di video ini.")

            os.unlink(tmp_input.name)
    else:
        st.info("Upload video terlebih dahulu untuk mulai deteksi safety.")


# ---------------------------------------------------------
# TAB 3: MONITORING DASHBOARD
# ---------------------------------------------------------
with tab_dashboard:
    st.subheader("📊 Monitoring Dashboard — Ringkasan Deteksi Safety")

    history = st.session_state.detection_history

    if not history:
        st.info("Belum ada data deteksi. Silakan proses gambar atau video di tab yang sesuai, kemudian kembali ke sini.")
    else:
        df_history = pd.DataFrame(history)

        # --- Summary Cards ---
        total_persons = len(df_history)
        total_violation = len(df_history[df_history["Status"] == "PELANGGARAN"])
        total_safety = len(df_history[df_history["Status"] == "SAFETY"])
        total_unknown = len(df_history[df_history["Status"] == "TIDAK DAPAT DIPASTIKAN"])

        # Hitung total APD dari APD column
        all_apds = [a.strip() for sublist in df_history["APD"].tolist() for a in sublist.split(",") if a.strip() not in ["-", ""]]
        total_helmet = sum(1 for a in all_apds if a == "Hardhat")
        total_vest = sum(1 for a in all_apds if a == "Safety Vest")
        total_mask = sum(1 for a in all_apds if a == "Mask")

        st.markdown("### 📈 Summary Statistik")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("👷 Total Person", total_persons)
        c2.metric("⛑️ Helmet Terdeteksi", total_helmet)
        c3.metric("🦺 Safety Vest Terdeteksi", total_vest)
        c4.metric("⚠️ Total Pelanggaran", total_violation)

        st.markdown("---")

        st.markdown("### 🚦 Status Safety Overview")
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("🟢 SAFETY", total_safety)
        sc2.metric("🔴 PELANGGARAN", total_violation)
        sc3.metric("🟡 TIDAK DAPAT DIPASTIKAN", total_unknown)

        st.markdown("---")

        # --- Recent Detections Table ---
        st.markdown("### 🕐 Deteksi Terbaru")
        df_recent = df_history.tail(20).copy().reset_index(drop=True)
        # Tampilkan icon status
        def status_icon(row):
            if row["Status"] == "PELANGGARAN":
                return f"🔴 {row['Status']}"
            elif row["Status"] == "SAFETY":
                return f"🟢 {row['Status']}"
            else:
                return f"🟡 {row['Status']}"
        df_recent["Status"] = df_recent.apply(status_icon, axis=1)
        st.dataframe(df_recent[["Time", "Source", "Person ID", "Status", "APD"]], use_container_width=True)

        st.markdown("---")

        # --- APD Breakdown Chart ---
        st.markdown("### 📊 APD Detection Breakdown")
        apd_counts = {"Hardhat": total_helmet, "Safety Vest": total_vest, "Mask": total_mask}
        df_apd = pd.DataFrame(list(apd_counts.items()), columns=["APD", "Count"])
        st.bar_chart(df_apd.set_index("APD"))


# ---------------------------------------------------------
# TAB 4: RIWAYAT DETEKSI
# ---------------------------------------------------------
with tab_history:
    st.subheader("📋 Riwayat Deteksi Safety")

    history = st.session_state.detection_history

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        if st.button("🗑️ Hapus Semua Riwayat", key="clear_history_btn"):
            st.session_state.detection_history = []
            st.rerun()

    if not history:
        st.info("Belum ada riwayat deteksi. Silakan proses gambar atau video terlebih dahulu.")
    else:
        df_history = pd.DataFrame(history)

        st.markdown(f"**Total Record:** {len(df_history)} entri")

        # Tabel lengkap dengan filter
        filter_source = st.selectbox(
            "Filter Sumber",
            options=["Semua", "Image", "Video"],
            key="history_filter_source"
        )
        filter_status = st.selectbox(
            "Filter Status",
            options=["Semua", "SAFETY", "PELANGGARAN", "TIDAK DAPAT DIPASTIKAN"],
            key="history_filter_status"
        )

        df_filtered = df_history.copy()
        if filter_source != "Semua":
            df_filtered = df_filtered[df_filtered["Source"] == filter_source]
        if filter_status != "Semua":
            df_filtered = df_filtered[df_filtered["Status"] == filter_status]

        st.dataframe(df_filtered, use_container_width=True)

        st.markdown("---")

        # Export CSV
        csv_bytes = df_filtered.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "📥 Export CSV (untuk Excel/Google Sheets)",
            data=csv_bytes,
            file_name=f"riwayat_safety_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key="export_history_csv"
        )


# ---------------------------------------------------------
# ---------------------------------------------------------
# TAB 5: DETEKSI PLAT KENDARAAN & NOMOR UNIT
# ---------------------------------------------------------
with tab_plate:
    st.subheader("🚗 Deteksi Plat Nomor & Nomor Unit Kendaraan Operasional")
    st.caption("Alur otomatis: Deteksi Kendaraan/Alat Berat (YOLO) ➔ Crop Area Kendaraan ➔ Direct EasyOCR (Pembacaan Plat & Nomor Unit Otomatis)")

    coco_model = load_coco_model()

    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        uploaded_plate_img = st.file_uploader(
            "Pilih gambar kendaraan / alat berat (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
            key="plate_image_uploader",
        )
    with col_p2:
        vehicle_conf_thresh = st.slider(
            "Confidence Deteksi Kendaraan",
            min_value=0.10, max_value=0.80, value=0.25, step=0.05,
            help="Threshold khusus deteksi kendaraan/truk. Nilai 0.20-0.30 direkomendasikan untuk truk tambang dan alat berat.",
            key="vehicle_conf_slider",
        )
        min_ocr_conf = st.slider(
            "Minimum Score OCR",
            min_value=0.10, max_value=0.90, value=0.20, step=0.05,
            help="Nilai minimum keyakinan pembacaan karakter teks OCR.",
            key="ocr_min_conf_slider",
        )

    if uploaded_plate_img is not None:
        file_bytes = np.frombuffer(uploaded_plate_img.read(), np.uint8)
        frame = cv.imdecode(file_bytes, cv.IMREAD_COLOR)

        if st.button("🔍 Deteksi Plat & Nomor Unit", key="process_plate_btn"):
            with st.spinner("Mendeteksi kendaraan & membaca plat/nomor unit via EasyOCR..."):
                annotated = frame.copy()
                plate_detections = []

                # 1. Cari semua kendaraan / alat berat
                vehicles = extract_vehicle_boxes(frame, coco_model, safety_model, conf_thresh=vehicle_conf_thresh)

                h_img, w_img = frame.shape[:2]

                if vehicles:
                    for idx, v in enumerate(vehicles):
                        vx1, vy1, vx2, vy2 = v["bbox"]
                        vx1, vy1 = max(0, vx1), max(0, vy1)
                        vx2, vy2 = min(w_img, vx2), min(h_img, vy2)

                        # Gambar bounding box kendaraan (Hijau)
                        cv.rectangle(annotated, (vx1, vy1), (vx2, vy2), (0, 255, 0), 3)
                        v_label = f"{v['class_name']} ({v['confidence']:.2f})"
                        (v_tw, v_th), _ = cv.getTextSize(v_label, cv.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        cv.rectangle(annotated, (vx1, max(0, vy1 - v_th - 8)), (vx1 + v_tw + 6, vy1), (0, 255, 0), -1)
                        cv.putText(annotated, v_label, (vx1 + 3, max(0, vy1 - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

                        # Crop area kendaraan
                        roi = frame[vy1:vy2, vx1:vx2]
                        if roi.size > 0:
                            # Langsung jalankan EasyOCR ke seluruh crop kendaraan (tanpa threshold klasik yang merusak gambar)
                            ocr_results = easyocr_reader.readtext(roi)

                            for box_points, raw_text, score in ocr_results:
                                clean_text = raw_text.strip()
                                clean_text = re.sub(r"[^A-Za-z0-9\s-]", "", clean_text).strip()
                                
                                if len(clean_text) >= 2 and score >= min_ocr_conf:
                                    # Hitung koordinat bounding box teks terhadap gambar utuh
                                    px1 = int(vx1 + min(p[0] for p in box_points))
                                    py1 = int(vy1 + min(p[1] for p in box_points))
                                    px2 = int(vx1 + max(p[0] for p in box_points))
                                    py2 = int(vy1 + max(p[1] for p in box_points))

                                    # Gambar bounding box teks (Merah)
                                    cv.rectangle(annotated, (px1, py1), (px2, py2), (0, 0, 255), 2)
                                    text_badge = f"{clean_text} ({score:.2f})"
                                    (t_tw, t_th), _ = cv.getTextSize(text_badge, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                                    cv.rectangle(annotated, (px1, max(0, py1 - t_th - 6)), (px1 + t_tw + 6, py1), (0, 0, 255), -1)
                                    cv.putText(annotated, text_badge, (px1 + 3, max(0, py1 - 4)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                                    plate_detections.append({
                                        "Objek / Kendaraan": f"{v['class_name']} #{idx+1}",
                                        "Score Kendaraan": f"{v['confidence']:.2f}",
                                        "Teks Terbaca (Plat / No Unit)": clean_text,
                                        "Confidence OCR": f"{score:.2f}",
                                        "Lokasi (X1, Y1, X2, Y2)": f"[{px1}, {py1}, {px2}, {py2}]",
                                    })
                else:
                    # Fallback jika YOLO tidak mendeteksi bounding box (misal gambar close-up plat)
                    st.info("ℹ️ Kotak kendaraan tidak terdeteksi YOLO dengan threshold saat ini. Menjalankan EasyOCR langsung pada seluruh gambar...")
                    ocr_results = easyocr_reader.readtext(frame)
                    for box_points, raw_text, score in ocr_results:
                        clean_text = raw_text.strip()
                        clean_text = re.sub(r"[^A-Za-z0-9\s-]", "", clean_text).strip()
                        if len(clean_text) >= 2 and score >= min_ocr_conf:
                            px1 = int(min(p[0] for p in box_points))
                            py1 = int(min(p[1] for p in box_points))
                            px2 = int(max(p[0] for p in box_points))
                            py2 = int(max(p[1] for p in box_points))

                            cv.rectangle(annotated, (px1, py1), (px2, py2), (0, 0, 255), 2)
                            text_badge = f"{clean_text} ({score:.2f})"
                            (t_tw, t_th), _ = cv.getTextSize(text_badge, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            cv.rectangle(annotated, (px1, max(0, py1 - t_th - 6)), (px1 + t_tw + 6, py1), (0, 0, 255), -1)
                            cv.putText(annotated, text_badge, (px1 + 3, max(0, py1 - 4)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                            plate_detections.append({
                                "Objek / Kendaraan": "Full Frame (Direct OCR)",
                                "Score Kendaraan": "-",
                                "Teks Terbaca (Plat / No Unit)": clean_text,
                                "Confidence OCR": f"{score:.2f}",
                                "Lokasi (X1, Y1, X2, Y2)": f"[{px1}, {py1}, {px2}, {py2}]",
                            })

            col1, col2 = st.columns(2)
            with col1:
                st.image(cv.cvtColor(frame, cv.COLOR_BGR2RGB), caption="Gambar Asli", use_container_width=True)
            with col2:
                st.image(cv.cvtColor(annotated, cv.COLOR_BGR2RGB), caption="Hasil Deteksi Kendaraan & EasyOCR", use_container_width=True)

            if plate_detections:
                st.markdown("### 📋 Hasil Pembacaan Teks / Plat Nomor / Nomor Unit")
                st.dataframe(pd.DataFrame(plate_detections), use_container_width=True)
            else:
                st.warning("⚠️ Tidak ada teks atau plat nomor yang terdeteksi dengan threshold saat ini. Coba turunkan slider 'Confidence Deteksi Kendaraan' atau 'Minimum Score OCR'.")



# ---------------------------------------------------------
# TAB 4: INFO MODEL
# ---------------------------------------------------------
with tab_info:
    st.subheader("Informasi Model & Arsitektur Safety")

    st.write(f"**File weights APD/Safety:** `{selected_weights}`")

    train_dir = os.path.dirname(os.path.dirname(selected_weights))

    col1, col2 = st.columns(2)
    results_png = os.path.join(train_dir, "results.png")
    confusion_png = os.path.join(train_dir, "confusion_matrix.png")

    with col1:
        st.markdown("**Kurva Loss & Metrik Training APD**")
        if os.path.exists(results_png):
            st.image(results_png, use_container_width=True)
        else:
            st.caption("File `results.png` tidak ditemukan di folder training ini.")

    with col2:
        st.markdown("**Confusion Matrix APD**")
        if os.path.exists(confusion_png):
            st.image(confusion_png, use_container_width=True)
        else:
            st.caption("File `confusion_matrix.png` tidak ditemukan di folder training ini.")

    st.markdown("---")
    st.markdown(
        """
        **Class yang Didukung Model APD:**
        `0: Hardhat`, `1: Mask`, `2: NO-Hardhat`, `3: NO-Mask`, `4: NO-Safety Vest`, 
        `5: Person`, `6: Safety Cone`, `7: Safety Vest`, `8: machinery`, `9: vehicle`
        """
    )
