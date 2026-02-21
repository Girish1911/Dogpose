import cv2
import csv
import os
import torch
import numpy as np
from ultralytics import YOLO
from visualize_ears_new import DogLandmarkNet, load_landmark_model, predict_on_crop # Re-use definitions
from ear_analyzer_new import EarSequenceAnalyzer 

# --- SETTINGS ---
DATA_SAVE_INTERVAL = 5 
MODEL_PATH = r"C:\Users\ADMIN\Documents\Dogpose\models\dog_face_landmark_v2_mse.pth"
CSV_PATH = 'ear_training_data_new.csv'
VIDEO_PATH = './test/11.mp4'

def collect_ear_data(video_path, model_path, csv_output_path):
    print(f"Processing Ear Data for: {video_path}")
    
    device = torch.device("cpu")
    landmark_net = load_landmark_model(model_path, device)
    detector = YOLO("yolov8n.pt")
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    ear_analyzer = EarSequenceAnalyzer(history_length=30, fps=fps)
    
    os.makedirs(os.path.dirname(os.path.abspath(csv_output_path)), exist_ok=True)
    file_exists = os.path.isfile(csv_output_path)
    
    fieldnames = [
        'video_file', 'frame_number', 
        'ear_angle_mean', 'ear_angle_std', 'ear_symmetry_mean', 'ear_span_ratio', 'ear_visibility_score',
        'manual_label'
    ]
    
    try:
        csv_file = open(csv_output_path, 'a', newline='')
    except PermissionError:
        print(f"Error: Close {csv_output_path} first.")
        return

    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()
        print(f"Created new CSV: {csv_output_path}")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        
        # 1. Detect Dog
        results = detector.predict(frame, classes=[16], verbose=False)
        if len(results[0].boxes) > 0:
            box = results[0].boxes.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, box)
            bbox = (x1, y1, x2 - x1, y2 - y1)
            
            # 2. Get 46 Landmarks
            landmarks = predict_on_crop(landmark_net, frame, bbox, device)
            
            # 3. Update Analyzer (Temporal data)
            if landmarks:
                ear_analyzer.update(landmarks)
        
        # 4. Save to CSV every interval
        if frame_count % DATA_SAVE_INTERVAL == 0:
            feats = ear_analyzer.get_features()
            row_data = {
                'video_file': os.path.basename(video_path),
                'frame_number': frame_count,
                **feats, 
                'manual_label': '' # You fill this in manually later!
            }
            writer.writerow(row_data)
            
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    csv_file.close()
    print("Done. CSV Updated.")

if __name__ == "__main__":
    collect_ear_data(VIDEO_PATH, MODEL_PATH, CSV_PATH)