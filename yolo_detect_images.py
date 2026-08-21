import os
import time
from datetime import datetime
from ultralytics import YOLO
from logger_helper import save_run_to_excel

def main():
    model_path = 'C:/VLM Safety/results_colab_100e/model_yolo_ku2/weights/best.pt'
    images_dir = 'css-data/test/images'
    
    print(f"Loading YOLO model from {model_path}...")
    model = YOLO(model_path)
    
    # Setup run metadata
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Find all images
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.rf')
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(image_extensions)]
    
    print(f"Found {len(image_files)} test images in {images_dir}.")
    
    detections_list = []
    class_counts = {}
    
    # Initialize class counts
    for class_name in model.names.values():
        class_counts[class_name] = 0
        
    total_time = 0
    
    for i, img_name in enumerate(image_files):
        img_path = os.path.join(images_dir, img_name)
        
        start_time = time.time()
        # Run inference (CPU mode explicitly)
        results = model(img_path, device='cpu', verbose=False)
        elapsed = time.time() - start_time
        total_time += elapsed
        
        # Parse results
        result = results[0]
        boxes = result.boxes
        
        # Current detection timestamp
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
                'item_id': img_name,
                'class_name': class_name,
                'confidence': conf,
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2
            })
            
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
        if (i+1) % 20 == 0 or (i+1) == len(image_files):
            print(f"Processed {i+1}/{len(image_files)} images...")
            
    # Calculate summary metrics
    total_detections = len(detections_list)
    avg_fps = len(image_files) / total_time if total_time > 0 else 0
    
    print(f"Inference completed in {total_time:.2f}s. Total detections: {total_detections}.")
    print(f"Average FPS: {avg_fps:.2f}")
    
    # Save to Excel
    save_run_to_excel(
        run_id=run_id,
        model_name="yolov8n_best_kaggle",
        date_str=date_str,
        items_processed=len(image_files),
        total_detections=total_detections,
        detections_list=detections_list,
        class_counts=class_counts,
        elapsed_time=total_time,
        avg_fps=avg_fps
    )

if __name__ == '__main__':
    main()
