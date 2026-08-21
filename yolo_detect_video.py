import os
import time
import cv2
from datetime import datetime
from ultralytics import YOLO
from logger_helper import save_run_to_excel

def main():
    model_path = 'C:/VLM Safety/results_colab_100e/model_yolo_ku2/weights/best.pt'
    video_path = 'source_files/source_files/hardhat.mp4'
    
    print(f"Loading YOLO model from {model_path}...")
    model = YOLO(model_path)
    
    # Setup run metadata
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print(f"Opening video from: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video at {video_path}")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video contains {total_frames} frames at {fps:.2f} FPS.")
    
    detections_list = []
    class_counts = {}
    
    # Initialize class counts
    for class_name in model.names.values():
        class_counts[class_name] = 0
        
    frame_count = 0
    processed_count = 0
    total_time = 0
    
    # Frame skip factor (process every 5th frame for speed on CPU)
    skip_factor = 5
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Skip frames
        if frame_count % skip_factor != 0:
            continue
            
        processed_count += 1
        
        # Perform detection on current frame
        start_time = time.time()
        results = model(frame, device='cpu', verbose=False)
        elapsed = time.time() - start_time
        total_time += elapsed
        
        # Parse results
        result = results[0]
        boxes = result.boxes
        
        detection_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = model.names[cls_id]
            conf = float(box.conf[0].item())
            
            # Coordinates
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = xyxy
            
            detections_list.append({
                'run_id': run_id,
                'timestamp': detection_timestamp,
                'item_id': f"Frame_{frame_count}",
                'class_name': class_name,
                'confidence': conf,
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2
            })
            
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
        if processed_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames...")
            
    cap.release()
    
    # Calculate summary metrics
    total_detections = len(detections_list)
    avg_fps = processed_count / total_time if total_time > 0 else 0
    
    print(f"Inference completed. Processed {processed_count} frames in {total_time:.2f}s. Total detections: {total_detections}.")
    print(f"Average FPS: {avg_fps:.2f}")
    
    # Save to Excel
    save_run_to_excel(
        run_id=run_id,
        model_name="yolov8n_best_kaggle",
        date_str=date_str,
        items_processed=processed_count,
        total_detections=total_detections,
        detections_list=detections_list,
        class_counts=class_counts,
        elapsed_time=total_time,
        avg_fps=avg_fps
    )

if __name__ == '__main__':
    main()
