import os
import pandas as pd
from datetime import datetime

def save_run_to_excel(run_id, model_name, date_str, items_processed, total_detections,
                        detections_list, class_counts, elapsed_time, avg_fps):
    """
    Saves the detection results and summary to an Excel file.
    
    detections_list: list of dicts with keys:
        - 'run_id'
        - 'timestamp'
        - 'item_id' (file name or frame number)
        - 'class_name'
        - 'confidence'
        - 'x1', 'y1', 'x2', 'y2'
        - 'track_id' (optional)
    """
    os.makedirs('results', exist_ok=True)
    
    # 1. Create DataFrame for detections
    df_detections = pd.DataFrame(detections_list)
    if df_detections.empty:
        df_detections = pd.DataFrame(columns=[
            'run_id', 'timestamp', 'nama_file/frame_number', 
            'class_terdeteksi', 'confidence', 'x1', 'y1', 'x2', 'y2', 'track_id'
        ])
    else:
        # Rename columns to match required schema
        df_detections = df_detections.rename(columns={
            'item_id': 'nama_file/frame_number',
            'class_name': 'class_terdeteksi',
        })
        # Ensure correct column order
        cols = ['run_id', 'timestamp', 'nama_file/frame_number', 'class_terdeteksi', 'confidence', 'x1', 'y1', 'x2', 'y2']
        if 'track_id' in df_detections.columns:
            cols.append('track_id')
        else:
            df_detections['track_id'] = None
            cols.append('track_id')
        df_detections = df_detections[cols]
        
    # 2. Create class counts string
    class_counts_str = ", ".join([f"{k}: {v}" for k, v in sorted(class_counts.items())])
    
    # 3. Create DataFrame for summary
    summary_data = {
        'run_id': [run_id],
        'model_dipakai': [model_name],
        'tanggal': [date_str],
        'jumlah_gambar/frame_diproses': [items_processed],
        'total_deteksi': [total_detections],
        'jumlah_per_class': [class_counts_str],
        'waktu_proses_total': [f"{elapsed_time:.2f}s"],
        'fps_rata_rata': [f"{avg_fps:.2f}"]
    }
    df_summary = pd.DataFrame(summary_data)
    
    # 4. Save to Excel
    filename = f"results/run_{run_id}.xlsx"
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_detections.to_excel(writer, sheet_name='detections', index=False)
        df_summary.to_excel(writer, sheet_name='summary', index=False)
        
    print(f"Saved run log to Excel: {filename}")
    return filename
