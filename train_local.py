"""
train_local.py
Training YOLOv8n dari nol dengan konfigurasi fixed.
Setelah selesai:
  - Simpan best model sebagai best_local_100e.pt
  - Log ke model_comparison.xlsx
  - Jalankan val pada test set dan simpan per-class metrics
"""
import os
import time
import shutil
import csv
import pandas as pd
from datetime import datetime
from ultralytics import YOLO

# ─── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = r"C:\VLM Safety"
DATA_YAML  = r"C:\VLM Safety\css-data\data.yaml"
MODEL_BASE = r"C:\VLM Safety\results_yolov8n_100e\kaggle\working\yolov8n.pt"  # pretrained base weights
EPOCHS     = 100
IMGSZ      = 640
BATCH_DEFAULT = 16
SEED       = 42
DEVICE     = "cpu"
LR0        = 0.01   # YOLOv8 default

COMPARISON_FILE = os.path.join(BASE_DIR, "model_comparison.xlsx")

CLASS_NAMES = [
    'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
    'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'
]

def ensure_model_comparison(filepath):
    """Create model_comparison.xlsx if it doesn't exist."""
    if not os.path.exists(filepath):
        cols = [
            'run_id', 'tanggal', 'model_type', 'epochs', 'batch', 'lr0',
            'imgsz', 'seed', 'mAP50', 'mAP50-95', 'precision', 'recall',
            'per_class_accuracy', 'waktu_training_total', 'val_loss_akhir',
            'train_loss_akhir', 'catatan'
        ]
        df = pd.DataFrame(columns=cols)
        df.to_excel(filepath, index=False)
        print(f"Created new model_comparison.xlsx at {filepath}")
    return filepath

def append_run_to_comparison(filepath, row_data: dict):
    """Append a new run result row to model_comparison.xlsx."""
    try:
        df = pd.read_excel(filepath)
    except Exception:
        df = pd.DataFrame()
    new_row = pd.DataFrame([row_data])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_excel(filepath, index=False)
    print(f"Appended run to {filepath}")

def read_results_csv(results_csv_path):
    """Read final row of results.csv and extract train/val losses & metrics."""
    if not os.path.exists(results_csv_path):
        return {}
    with open(results_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return {}
    last = rows[-1]   # last epoch
    # strip whitespace from keys
    last = {k.strip(): v.strip() for k, v in last.items()}
    return last

def run_val_on_test(model, run_id, comparison_filepath):
    """Run yolo val on test split and save per-class metrics to a new sheet."""
    print("\nRunning validation on TEST set...")
    val_results = model.val(
        data=DATA_YAML,
        split='test',
        device=DEVICE,
        verbose=True
    )

    # Per-class AP50
    per_class_ap = {}
    if hasattr(val_results, 'ap_class_index') and val_results.ap_class_index is not None:
        for idx, cls_idx in enumerate(val_results.ap_class_index):
            cls_name = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else str(cls_idx)
            ap_val = val_results.box.ap50[idx] if hasattr(val_results.box, 'ap50') else 'N/A'
            per_class_ap[cls_name] = round(float(ap_val), 4) if ap_val != 'N/A' else 'N/A'

    overall_map50    = round(float(val_results.box.map50), 4)
    overall_map5095  = round(float(val_results.box.map), 4)
    overall_prec     = round(float(val_results.box.mp), 4)
    overall_recall   = round(float(val_results.box.mr), 4)

    print(f"\nTest set val results:")
    print(f"  mAP50:    {overall_map50}")
    print(f"  mAP50-95: {overall_map5095}")
    print(f"  Precision:{overall_prec}")
    print(f"  Recall:   {overall_recall}")
    print(f"  Per-class AP50: {per_class_ap}")

    # Append test-val sheet to model_comparison.xlsx
    try:
        with pd.ExcelWriter(comparison_filepath, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            rows = []
            for cls_name, ap in per_class_ap.items():
                rows.append({
                    'run_id': run_id,
                    'class': cls_name,
                    'AP50': ap,
                    'mAP50_overall': overall_map50,
                    'mAP50-95_overall': overall_map5095,
                    'precision_overall': overall_prec,
                    'recall_overall': overall_recall
                })
            df_val = pd.DataFrame(rows)
            df_val.to_excel(writer, sheet_name='test_val_perclass', index=False)
        print(f"Saved per-class test val to sheet 'test_val_perclass' in {comparison_filepath}")
    except Exception as e:
        print(f"Warning: Could not write test_val sheet: {e}")

    return overall_map50, overall_map5095, overall_prec, overall_recall, per_class_ap


def main():
    run_id = f"local_100e_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("=" * 60)
    print(f"VLM Safety - Local Training Run")
    print(f"run_id   : {run_id}")
    print(f"tanggal  : {date_str}")
    print(f"model    : yolov8n")
    print(f"epochs   : {EPOCHS}")
    print(f"batch    : {BATCH_DEFAULT}")
    print(f"imgsz    : {IMGSZ}")
    print(f"seed     : {SEED}")
    print(f"device   : {DEVICE}")
    print(f"data     : {DATA_YAML}")
    print("=" * 60)

    # Ensure model_comparison.xlsx exists
    ensure_model_comparison(COMPARISON_FILE)

    # Load model
    print(f"\nLoading base model from {MODEL_BASE}...")
    model = YOLO(MODEL_BASE)

    # Start training
    print("\nStarting training... (this will take several hours on CPU)")
    batch_size = BATCH_DEFAULT
    start_time = time.time()
    try:
        results = model.train(
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=batch_size,
            seed=SEED,
            device=DEVICE,
            project=os.path.join(BASE_DIR, "runs", "detect"),
            name="train_local_100e",
            exist_ok=False,
            verbose=True,
            lr0=LR0,
            pretrained=True,
        )
    except Exception as e:
        print(f"\nERROR during training: {e}")
        print("Trying with batch=8 (reduced for RAM)...")
        batch_size = 8
        print("NOTE: batch size reduced from 16 to 8 due to memory constraints")
        results = model.train(
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=batch_size,
            seed=SEED,
            device=DEVICE,
            project=os.path.join(BASE_DIR, "runs", "detect"),
            name="train_local_100e",
            exist_ok=True,
            verbose=True,
            lr0=LR0,
            pretrained=True,
        )

    elapsed = time.time() - start_time
    elapsed_str = f"{elapsed/3600:.2f} jam ({elapsed:.0f}s)"
    print(f"\nTraining completed in {elapsed_str}!")

    # Locate best.pt from training run
    save_dir = results.save_dir if hasattr(results, 'save_dir') else None
    best_pt_src = None
    if save_dir:
        candidate = os.path.join(str(save_dir), "weights", "best.pt")
        if os.path.exists(candidate):
            best_pt_src = candidate

    # Copy to best_local_100e.pt
    best_local_path = os.path.join(BASE_DIR, "best_local_100e.pt")
    if best_pt_src:
        shutil.copy2(best_pt_src, best_local_path)
        print(f"\nSaved best model to: {best_local_path}")
        print(f"Source: {best_pt_src}")
    else:
        print("WARNING: Could not find best.pt in training output folder!")

    # Read results.csv for final metrics
    results_csv = os.path.join(str(save_dir), "results.csv") if save_dir else None
    csv_data = read_results_csv(results_csv) if results_csv else {}

    # Extract metrics from results.csv
    map50       = csv_data.get('metrics/mAP50(B)', 'N/A')
    map5095     = csv_data.get('metrics/mAP50-95(B)', 'N/A')
    precision   = csv_data.get('metrics/precision(B)', 'N/A')
    recall      = csv_data.get('metrics/recall(B)', 'N/A')
    val_loss    = csv_data.get('val/box_loss', 'N/A')
    train_loss  = csv_data.get('train/box_loss', 'N/A')

    print(f"\nFinal epoch metrics from results.csv:")
    print(f"  mAP50:       {map50}")
    print(f"  mAP50-95:    {map5095}")
    print(f"  Precision:   {precision}")
    print(f"  Recall:      {recall}")
    print(f"  Val box loss: {val_loss}")
    print(f"  Train box loss: {train_loss}")

    # Run validation on test set and get per-class metrics
    loaded_model = YOLO(best_local_path if os.path.exists(best_local_path) else best_pt_src)
    map50_t, map5095_t, prec_t, rec_t, per_class = run_val_on_test(
        loaded_model, run_id, COMPARISON_FILE
    )

    # Format per-class as string
    per_class_str = "; ".join([f"{k}:{v}" for k, v in per_class.items()])

    # Log to model_comparison.xlsx (summary sheet)
    row = {
        'run_id':               run_id,
        'tanggal':              date_str,
        'model_type':           'yolov8n',
        'epochs':               EPOCHS,
        'batch':                batch_size,
        'lr0':                  LR0,
        'imgsz':                IMGSZ,
        'seed':                 SEED,
        'mAP50':                map50_t,
        'mAP50-95':             map5095_t,
        'precision':            prec_t,
        'recall':               rec_t,
        'per_class_accuracy':   per_class_str,
        'waktu_training_total': elapsed_str,
        'val_loss_akhir':       val_loss,
        'train_loss_akhir':     train_loss,
        'catatan':              f"Local training, seed=42, device=cpu. Model: {best_local_path}"
    }
    append_run_to_comparison(COMPARISON_FILE, row)

    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING SELESAI - RINGKASAN")
    print("=" * 60)
    print(f"  Run ID:              {run_id}")
    print(f"  Model disimpan:      {best_local_path}")
    print(f"  Training folder:     {save_dir}")
    print(f"  Waktu training:      {elapsed_str}")
    print(f"  mAP50 (test):        {map50_t}")
    print(f"  mAP50-95 (test):     {map5095_t}")
    print(f"  Precision (test):    {prec_t}")
    print(f"  Recall (test):       {rec_t}")
    print(f"  model_comparison.xlsx: {COMPARISON_FILE}")
    print("=" * 60)


if __name__ == '__main__':
    main()
