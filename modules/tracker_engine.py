import os
import sys
import time
from collections import Counter, defaultdict
import cv2
import numpy as np
from ultralytics import YOLO

class ByteTrackEngine:
    """
    Modul 1: Multi-Object Video Tracking menggunakan YOLOv8 dan ByteTrack.
    Melacak pekerja dan perlengkapan APD secara persisten antar-frame pada video/CCTV.
    """
    def __init__(self, model_path="C:/VLM Safety/results_colab_100e/model_yolo_ku2/weights/best.pt", 
                 tracker_type="bytetrack.yaml", conf_thresh=0.35, iou_thresh=0.5):
        self.model_path = model_path
        self.tracker_type = tracker_type
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        
        print(f"[ByteTrackEngine] Memuat model YOLOv8 dari: {self.model_path}")
        self.model = YOLO(self.model_path)
        self.class_names = self.model.names
        print(f"[ByteTrackEngine] Model berhasil dimuat. Total kelas terdaftar: {len(self.class_names)}")
        print(f"[ByteTrackEngine] Daftar kelas: {self.class_names}")

    def process_video(self, video_source="C:/VLM Safety/source_files/source_files/hardhat.mp4", 
                      output_path="C:/VLM Safety/outputs/tracked_videos/tracked_hardhat.mp4",
                      max_frames=None, save_video=True, verbose=True):
        """
        Menjalankan tracking pada video dan menghasilkan output video beranotasi serta riwayat tracking.
        """
        if not os.path.exists(video_source):
            raise FileNotFoundError(f"File video input tidak ditemukan di: {video_source}")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cap = cv2.VideoCapture(video_source)
        
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        total_to_process = min(total_video_frames, max_frames) if max_frames else total_video_frames
        print(f"\n[ByteTrackEngine] Mulai memproses video: {video_source}")
        print(f"  • Resolusi       : {width} x {height}")
        print(f"  • FPS Asli       : {fps:.2f}")
        print(f"  • Total Frame    : {total_to_process} frame")
        print(f"  • Confidence Cut : {self.conf_thresh}")
        print(f"  • Output Path    : {output_path}")

        # Inisialisasi VideoWriter
        writer = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Struktur penyimpanan data tracking per Track ID
        # track_records[track_id] = {
        #     'first_frame': int,
        #     'last_frame': int,
        #     'total_appearances': int,
        #     'class_history': Counter(),
        #     'best_crops': list of (crop_img, conf),
        #     'last_bbox': (x1, y1, x2, y2)
        # }
        track_records = defaultdict(lambda: {
            'first_frame': 0,
            'last_frame': 0,
            'total_appearances': 0,
            'class_history': Counter(),
            'best_crops': [],
            'last_bbox': None
        })

        frame_idx = 0
        start_time = time.time()

        # Generator tracking Ultralytics
        results_generator = self.model.track(
            source=video_source,
            tracker=self.tracker_type,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            stream=True,
            verbose=False,
            persist=True
        )

        for result in results_generator:
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            orig_frame = result.orig_img.copy()
            annotated_frame = orig_frame.copy()

            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
                confs = boxes.conf.cpu().numpy() if boxes.conf is not None else []
                cls_ids = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else []
                track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
                    conf = float(confs[i])
                    cls_id = int(cls_ids[i])
                    cls_name = self.class_names.get(cls_id, str(cls_id))
                    
                    # Track ID dari ByteTrack (jika objek berhasil di-track)
                    t_id = int(track_ids[i]) if track_ids is not None else None

                    # Warna bounding box berdasarkan kepatuhan
                    # Hijau untuk kepatuhan, Merah untuk pelanggaran, Biru untuk umum/orang
                    if 'NO-' in cls_name:
                        color = (0, 0, 255) # Merah (Pelanggaran APD)
                    elif cls_name in ['Hardhat', 'Safety Vest', 'Mask']:
                        color = (0, 255, 0) # Hijau (Patuh)
                    else:
                        color = (255, 140, 0) # Biru/Oranye (Person / Lainnya)

                    # Update record jika memiliki track ID
                    if t_id is not None:
                        rec = track_records[t_id]
                        if rec['total_appearances'] == 0:
                            rec['first_frame'] = frame_idx
                        rec['last_frame'] = frame_idx
                        rec['total_appearances'] += 1
                        rec['class_history'][cls_name] += 1
                        rec['last_bbox'] = (x1, y1, x2, y2)

                        # Simpan crop dengan confidence score tertinggi untuk input OCR Modul 2
                        if x2 > x1 and y2 > y1:
                            crop_w = x2 - x1
                            crop_h = y2 - y1
                            if crop_w > 40 and crop_h > 40: # Filter crop yang tidak terlalu kecil
                                crop_img = orig_frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)].copy()
                                rec['best_crops'].append((crop_img, conf))
                                # Sortir berdasarkan confidence tertinggi dan simpan top 5 terbaik
                                rec['best_crops'] = sorted(rec['best_crops'], key=lambda x: x[1], reverse=True)[:5]

                        label_text = f"ID:{t_id} {cls_name} ({conf:.2f})"
                    else:
                        label_text = f"{cls_name} ({conf:.2f})"

                    # Gambar Bounding Box & Label
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Background text label agar terbaca jelas
                    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(annotated_frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(annotated_frame, label_text, (x1 + 2, max(th, y1 - 4)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Tambahkan Informasi OSD (On-Screen Display) di sudut atas frame
            active_ids = len([tid for tid, rec in track_records.items() if rec['last_frame'] == frame_idx])
            info_text = f"Frame: {frame_idx}/{total_to_process} | Tracked Objects: {len(track_records)} | Active: {active_ids}"
            cv2.putText(annotated_frame, info_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if writer:
                writer.write(annotated_frame)

            if verbose and (frame_idx % 100 == 0 or frame_idx == total_to_process):
                elapsed = time.time() - start_time
                fps_calc = frame_idx / elapsed if elapsed > 0 else 0
                print(f"  [Progress] Frame {frame_idx}/{total_to_process} ({(frame_idx/total_to_process)*100:.1f}%) - Speed: {fps_calc:.1f} FPS")

        cap.release()
        if writer:
            writer.release()

        elapsed_total = time.time() - start_time
        print(f"\n[ByteTrackEngine] Selesai memproses tracking!")
        print(f"  • Waktu Eksekusi    : {elapsed_total:.2f} detik ({frame_idx/elapsed_total:.1f} FPS)")
        print(f"  • Total Track ID    : {len(track_records)} objek terdeteksi")
        print(f"  • Video Output      : {output_path}")

        return track_records, output_path

if __name__ == "__main__":
    engine = ByteTrackEngine()
    # Menguji tracking pada 300 frame pertama untuk validasi cepat dan akurat
    records, out_video = engine.process_video(
        video_source="C:/VLM Safety/source_files/source_files/hardhat.mp4",
        output_path="C:/VLM Safety/outputs/tracked_videos/tracked_hardhat.mp4",
        max_frames=300,
        save_video=True
    )
    print("\n--- RINGKASAN TRACK ID HASIL UJI COBA ---")
    for tid, rec in sorted(records.items()):
        dom_class = rec['class_history'].most_common(1)[0] if rec['class_history'] else ("Unknown", 0)
        print(f"Track ID #{tid:02d}: Muncul di Frame {rec['first_frame']} -> {rec['last_frame']} "
              f"(Total: {rec['total_appearances']} frame) | Kelas Dominan: {dom_class[0]} ({dom_class[1]}x)")
