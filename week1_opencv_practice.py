import os
import cv2

def main():
    # Setup directories
    output_dir = 'results/opencv_practice'
    os.makedirs(output_dir, exist_ok=True)
    
    # Path to sample image
    image_path = 'source_files/source_files/construction-safety.jpg'
    print(f"Loading image from: {image_path}")
    
    # 1. Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")
        
    h, w, c = img.shape
    print(f"Original image size: {w}x{h} with {c} channels")
    
    # 2. Resize the image to a standard 640x640 resolution
    target_size = (640, 640)
    resized = cv2.resize(img, target_size)
    resized_path = os.path.join(output_dir, '1_resized.jpg')
    cv2.imwrite(resized_path, resized)
    print(f"Saved resized image to: {resized_path}")
    
    # 3. Convert to Grayscale
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_path = os.path.join(output_dir, '2_grayscale.jpg')
    cv2.imwrite(gray_path, grayscale)
    print(f"Saved grayscale image to: {gray_path}")
    
    # 4. Apply Gaussian Blur
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    blur_path = os.path.join(output_dir, '3_blurred.jpg')
    cv2.imwrite(blur_path, blurred)
    print(f"Saved blurred image to: {blur_path}")
    
    # 5. Apply Canny Edge Detection
    edges = cv2.Canny(blurred, 50, 150)
    edges_path = os.path.join(output_dir, '4_edges.jpg')
    cv2.imwrite(edges_path, edges)
    print(f"Saved edges image to: {edges_path}")
    
    # 6. Draw manual bounding box on the resized image
    # Drawing a bounding box around a worker in the image
    boxed = resized.copy()
    x1, y1, x2, y2 = 150, 100, 450, 600
    color = (0, 0, 255) # BGR: Red
    thickness = 3
    cv2.rectangle(boxed, (x1, y1), (x2, y2), color, thickness)
    
    # Add label
    label = "Person: 0.95 (Manual BBox)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
    cv2.rectangle(boxed, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1) # Filled rectangle
    cv2.putText(boxed, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), font_thickness)
    
    boxed_path = os.path.join(output_dir, '5_final_boxed.jpg')
    cv2.imwrite(boxed_path, boxed)
    print(f"Saved final boxed image to: {boxed_path}")
    print("OpenCV practice successfully completed!")

if __name__ == '__main__':
    main()
