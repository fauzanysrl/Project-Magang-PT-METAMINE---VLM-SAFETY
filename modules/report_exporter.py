import os
import sys
import datetime
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class SafetyReportExporter:
    """
    Modul 3: Generator Laporan Kepatuhan APD / K3 ke Format Excel (.xlsx).
    Menggunakan pendekatan Event-Based Logging secara default agar file rapi dan tidak membengkak.
    """
    def __init__(self, output_dir="C:/VLM Safety/outputs/reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_report(self, track_records, ocr_engine, fps=25.0, 
                        report_filename="safety_compliance_report.xlsx"):
        """
        Menyusun data tracking dan OCR menjadi laporan Excel komprehensif dengan 2 Sheet:
        - Sheet 1: Ringkasan Kepatuhan per Pekerja (Worker Compliance Summary)
        - Sheet 2: Log Kejadian Pelanggaran (Event-Based Violation Log)
        """
        output_file_path = os.path.join(self.output_dir, report_filename)
        print(f"\n[ReportExporter] Mulai menyusun laporan K3 ke: {output_file_path}")

        summary_rows = []
        event_rows = []
        event_counter = 1

        for track_id, data in sorted(track_records.items()):
            classes = data['class_history']
            first_frame = data['first_frame']
            last_frame = data['last_frame']
            appearances = data['total_appearances']
            
            # Waktu dalam format menit:detik
            time_start = f"{int(first_frame / fps // 60):02d}:{int(first_frame / fps % 60):02d}"
            time_end = f"{int(last_frame / fps // 60):02d}:{int(last_frame / fps % 60):02d}"

            # Identitas OCR Voted
            worker_id_str = ocr_engine.get_voted_identity(track_id)

            # Analisis Status Pelanggaran APD
            no_hardhat_count = classes.get('NO-Hardhat', 0)
            hardhat_count = classes.get('Hardhat', 0)
            
            no_vest_count = classes.get('NO-Safety Vest', 0)
            vest_count = classes.get('Safety Vest', 0)

            no_mask_count = classes.get('NO-Mask', 0)
            mask_count = classes.get('Mask', 0)

            # Penentuan status kepatuhan tiap APD
            status_helmet = "TIDAK PATUH" if no_hardhat_count > hardhat_count else ("PATUH" if hardhat_count > 0 else "TIDAK TERDETEKSI")
            status_vest = "TIDAK PATUH" if no_vest_count > vest_count else ("PATUH" if vest_count > 0 else "TIDAK TERDETEKSI")
            status_mask = "TIDAK PATUH" if no_mask_count > mask_count else ("PATUH" if mask_count > 0 else "TIDAK TERDETEKSI")

            # Status Akhir Kepatuhan
            has_violation = (status_helmet == "TIDAK PATUH") or (status_vest == "TIDAK PATUH")
            final_status = "PELANGGARAN K3" if has_violation else "PATUH STANDAR"

            # Rekomendasi Tindakan
            if has_violation:
                violations = []
                if status_helmet == "TIDAK PATUH":
                    violations.append("Wajib Memakai Helm Proyek")
                if status_vest == "TIDAK PATUH":
                    violations.append("Wajib Menggunakan Rompi Reflektif")
                action_needed = "Peringatan HSE: " + ", ".join(violations)
            else:
                action_needed = "Kepatuhan Terpenuhi (Izin Kerja Aktif)"

            summary_rows.append({
                "Track ID": f"#{track_id:02d}",
                "Identitas Pekerja (OCR)": worker_id_str,
                "Durasi Aktif": f"{appearances} frame ({time_start} - {time_end})",
                "Helm Keselamatan": status_helmet,
                "Rompi K3": status_vest,
                "Masker": status_mask,
                "Status K3": final_status,
                "Tindakan / Rekomendasi": action_needed
            })

            # Event-Based Logging: Tambahkan ke log insiden jika ada pelanggaran spesifik
            if has_violation:
                if status_helmet == "TIDAK PATUH":
                    event_rows.append({
                        "No": event_counter,
                        "Waktu Kejadian": time_start,
                        "Frame": first_frame,
                        "Track ID": f"#{track_id:02d}",
                        "Identitas (OCR)": worker_id_str,
                        "Jenis Pelanggaran": "Tidak Mengenakan Helm Proyek (NO-Hardhat)",
                        "Tingkat Risiko": "TINGGI",
                        "Status Tindak Lanjut": "Belum Ditegur"
                    })
                    event_counter += 1
                
                if status_vest == "TIDAK PATUH":
                    event_rows.append({
                        "No": event_counter,
                        "Waktu Kejadian": time_start,
                        "Frame": first_frame,
                        "Track ID": f"#{track_id:02d}",
                        "Identitas (OCR)": worker_id_str,
                        "Jenis Pelanggaran": "Tidak Mengenakan Rompi Keselamatan (NO-Safety Vest)",
                        "Tingkat Risiko": "SEDANG",
                        "Status Tindak Lanjut": "Belum Ditegur"
                    })
                    event_counter += 1

        # Buat Excel Workbook dengan openpyxl
        df_summary = pd.DataFrame(summary_rows)
        df_events = pd.DataFrame(event_rows) if event_rows else pd.DataFrame([{
            "No": 1, "Waktu Kejadian": "-", "Frame": "-", "Track ID": "-", 
            "Identitas (OCR)": "-", "Jenis Pelanggaran": "Tidak Ditemukan Pelanggaran", 
            "Tingkat Risiko": "AMAN", "Status Tindak Lanjut": "N/A"
        }])

        with pd.ExcelWriter(output_file_path, engine='openpyxl') as writer:
            df_summary.to_excel(writer, sheet_name='Ringkasan Pekerja', index=False)
            df_events.to_excel(writer, sheet_name='Log Insiden K3 (Event-Based)', index=False)

        # Beri Style, Warna, dan Format Tabel
        self._apply_excel_styling(output_file_path)
        print(f"[ReportExporter] Laporan K3 berhasil dibuat: {output_file_path}")
        return output_file_path

    def _apply_excel_styling(self, file_path):
        """
        Menambahkan styling profesional pada workbook Excel:
        - Header warna Biru Tua (#1F497D) dengan font putih tebal.
        - Warna hijau lembut untuk PATUH (#D4EDDA) dan merah lembut untuk PELANGGARAN (#F8D7DA).
        - Border tipis dan auto-fit lebar kolom.
        """
        wb = openpyxl.load_workbook(file_path)
        
        header_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
        header_fill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
        align_center = Alignment(horizontal='center', vertical='center')
        align_left = Alignment(horizontal='left', vertical='center')
        
        pass_fill = PatternFill(start_color='D4EDDA', end_color='D4EDDA', fill_type='solid')
        pass_font = Font(name='Calibri', size=10, color='155724', bold=True)
        
        fail_fill = PatternFill(start_color='F8D7DA', end_color='F8D7DA', fill_type='solid')
        fail_font = Font(name='Calibri', size=10, color='721C24', bold=True)
        
        thin_border = Border(
            left=Side(style='thin', color='D3D3D3'),
            right=Side(style='thin', color='D3D3D3'),
            top=Side(style='thin', color='D3D3D3'),
            bottom=Side(style='thin', color='D3D3D3')
        )

        for sheetname in wb.sheetnames:
            ws = wb[sheetname]
            
            # Format Header Row
            for col_idx in range(1, ws.max_column + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = align_center

            # Format Data Rows & Conditional Coloring
            for row_idx in range(2, ws.max_row + 1):
                for col_idx in range(1, ws.max_column + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.border = thin_border
                    cell.alignment = align_center if col_idx in [1, 3, 4, 5, 6, 7] else align_left
                    
                    val_str = str(cell.value)
                    if "PATUH STANDAR" in val_str or "PATUH" == val_str:
                        cell.fill = pass_fill
                        cell.font = pass_font
                    elif "PELANGGARAN" in val_str or "TIDAK PATUH" == val_str or "TINGGI" == val_str:
                        cell.fill = fail_fill
                        cell.font = fail_font

            # Auto-fit Column Width
            for col in ws.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                col_letter = get_column_letter(col[0].column)
                ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

        wb.save(file_path)

if __name__ == "__main__":
    from modules.tracker_engine import ByteTrackEngine
    from modules.ocr_engine import OCREngine

    print("--- MENJALANKAN PIPELINE LENGKAP (Tracking -> OCR -> Export Excel) ---")
    tracker = ByteTrackEngine()
    ocr = OCREngine(gpu=False)
    exporter = SafetyReportExporter()

    # Eksekusi tracking 150 frame
    track_records, _ = tracker.process_video(
        video_source="C:/VLM Safety/source_files/source_files/hardhat.mp4",
        output_path="C:/VLM Safety/outputs/tracked_videos/tracked_hardhat.mp4",
        max_frames=150,
        save_video=False
    )

    # Proses OCR pada potongan terbaik tiap Track ID
    for tid, rec in track_records.items():
        for crop_img, conf in rec['best_crops']:
            ocr.process_track_crop(tid, crop_img, current_frame=rec['first_frame'])

    # Ekspor laporan Excel
    excel_path = exporter.generate_report(track_records, ocr, fps=29.97)
    print(f"\n[SUKSES] Seluruh Pipeline Teruji! Laporan Excel tersedia di: {excel_path}")
