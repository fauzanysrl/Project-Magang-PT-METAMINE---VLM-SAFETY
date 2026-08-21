import os
import re
from collections import Counter, defaultdict
import cv2
import numpy as np
import easyocr

# ==============================================================================
# PARAMETER KONFIGURASI OCR (Mudah Disesuaikan)
# ==============================================================================
OCR_INTERVAL = 20        # Interval pemanggilan OCR (setiap N frame per Track ID)
MIN_CONFIDENCE = 0.30     # Ambang batas minimal confidence score EasyOCR
MIN_CROP_SIZE = (35, 35)  # Ukuran minimum crop (lebar, tinggi) agar layak dibaca OCR
SAVE_DEBUG_CROPS = True   # Simpan sampel potongan gambar ke folder outputs/ocr_crops/
# ==============================================================================

class OCREngine:
    """
    Modul 2: Ekstraksi Teks & Identitas Pekerja / APD menggunakan EasyOCR
    dengan Preprocessing Citra dan Sistem Majority Voting per Track ID.
    """
    def __init__(self, languages=['en'], gpu=False, crop_output_dir="C:/VLM Safety/outputs/ocr_crops"):
        self.crop_output_dir = crop_output_dir
        os.makedirs(self.crop_output_dir, exist_ok=True)
        
        print(f"[OCREngine] Menginisialisasi EasyOCR (Bahasa: {languages}, GPU: {gpu})...")
        self.reader = easyocr.Reader(languages, gpu=gpu, verbose=False)
        print("[OCREngine] EasyOCR Reader siap digunakan.")

        # Penyimpanan riwayat teks per Track ID untuk sistem voting
        # voting_registry[track_id] = Counter({'ID-01': 5, 'SAFETY': 2})
        self.voting_registry = defaultdict(Counter)
        self.best_confidence = defaultdict(float)
        self.last_ocr_frame = defaultdict(int)

    def preprocess_roi(self, crop_img):
        """
        Meningkatkan kualitas gambar ROI potongan agar teks lebih kontras dan mudah dibaca:
        1. Resize 2x untuk meningkatkan resolusi karakter kecil.
        2. Konversi ke Grayscale.
        3. CLAHE (Contrast Limited Adaptive Histogram Equalization) untuk pemerataan kontras.
        4. Median Blur ringan untuk mengurangi noise.
        """
        if crop_img is None or crop_img.size == 0:
            return None

        h, w = crop_img.shape[:2]
        if h < MIN_CROP_SIZE[1] or w < MIN_CROP_SIZE[0]:
            return None

        # 1. Perbesar resolusi (Upscale 2x)
        resized = cv2.resize(crop_img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        # 2. Grayscale
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized

        # 3. Peningkatan Kontras Adaptif (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(gray)

        # 4. Filter Denoising
        denoised = cv2.medianBlur(contrast_enhanced, 3)

        return denoised

    def clean_text(self, text):
        """
        Membersihkan string hasil OCR dari karakter noise/aneh.
        """
        if not text:
            return ""
        # Hanya izinkan huruf, angka, tanda strip, dan spasi
        cleaned = re.sub(r'[^A-Za-z0-9\-\s]', '', text).strip().upper()
        return cleaned

    def read_text_from_roi(self, crop_img):
        """
        Mengekstrak teks dan confidence score dari gambar ROI.
        """
        processed_img = self.preprocess_roi(crop_img)
        if processed_img is None:
            return "", 0.0

        try:
            results = self.reader.readtext(processed_img)
            if not results:
                return "", 0.0

            # Filter hasil berdasarkan confidence tertinggi
            valid_texts = []
            max_conf = 0.0

            for bbox, text, conf in results:
                cleaned = self.clean_text(text)
                if len(cleaned) >= 2 and conf >= MIN_CONFIDENCE:
                    valid_texts.append(cleaned)
                    if conf > max_conf:
                        max_conf = conf

            combined_text = " ".join(valid_texts)
            return combined_text, max_conf
        except Exception as e:
            return "", 0.0

    def process_track_crop(self, track_id, crop_img, current_frame):
        """
        Memproses crop pekerja berdasarkan interval OCR_INTERVAL dan memperbarui voting.
        """
        # Cek apakah sudah waktunya menjalankan OCR untuk track_id ini
        if current_frame - self.last_ocr_frame[track_id] < OCR_INTERVAL:
            return self.get_voted_identity(track_id)

        self.last_ocr_frame[track_id] = current_frame
        detected_text, conf = self.read_text_from_roi(crop_img)

        if detected_text:
            self.voting_registry[track_id][detected_text] += 1
            if conf > self.best_confidence[track_id]:
                self.best_confidence[track_id] = conf

            # Simpan sampel crop untuk verifikasi visual jika diaktifkan
            if SAVE_DEBUG_CROPS:
                sample_filename = f"crop_id_{track_id:02d}_frame_{current_frame}_{detected_text.replace(' ', '_')}.jpg"
                sample_path = os.path.join(self.crop_output_dir, sample_filename)
                if not os.path.exists(sample_path):
                    cv2.imwrite(sample_path, crop_img)

        return self.get_voted_identity(track_id)

    def get_voted_identity(self, track_id):
        """
        Mengambil identitas final hasil Majority Voting per Track ID.
        Jika belum ada teks yang terbaca, menghasilkan nama fallback 'PEKERJA #[track_id]'.
        """
        counter = self.voting_registry[track_id]
        if counter:
            most_voted_text, count = counter.most_common(1)[0]
            return f"{most_voted_text} (#{track_id})"
        else:
            return f"PEKERJA #{track_id:02d}"

if __name__ == "__main__":
    ocr = OCREngine(gpu=False)
    
    # Uji coba EasyOCR pada gambar buatan sintetis (ID Tag) untuk memastikan engine berfungsi 100%
    dummy_roi = np.zeros((100, 250, 3), dtype=np.uint8) + 240
    cv2.putText(dummy_roi, "SAFETY-01", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
    
    text, conf = ocr.read_text_from_roi(dummy_roi)
    print(f"\n[Test Dummy OCR] Teks Terdeteksi: '{text}' | Confidence: {conf:.2f}")
    
    voted = ocr.process_track_crop(track_id=1, crop_img=dummy_roi, current_frame=20)
    print(f"[Test Voting] Identitas Terpilih: {voted}")
