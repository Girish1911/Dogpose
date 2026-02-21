import cv2
import numpy as np
import onnxruntime as ort
import csv
import os
import sys

# --- PATH HACK: Allow importing from parent directory ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from head_analyzer import HeadSequenceAnalyzer # <--- NEW IMPORT

# --- SETTINGS ---
DATA_SAVE_INTERVAL = 5 

class DogPoseEstimator:
    # (Simplified Estimator - Same as before)
    def __init__(self, onnx_model_path):
        self.session = ort.InferenceSession(onnx_model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = (640, 640)

    def preprocess(self, image):
        self.original_h, self.original_w = image.shape[:2]
        resized_image = cv2.resize(image, self.input_shape)
        rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        normalized_image = rgb_image.astype(np.float32) / 255.0
        return np.expand_dims(np.transpose(normalized_image, (2, 0, 1)), axis=0)

    def predict_frame(self, frame):
        input_tensor = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        output_data = outputs[0][0].T
        bboxes, confidences, final_detections = [], [], []
        scale_w, scale_h = self.original_w / 640, self.original_h / 640

        for detection in output_data:
            if detection[4] > 0.35:
                x_c, y_c, w, h = detection[:4]
                bboxes.append([int((x_c-w/2)*scale_w), int((y_c-h/2)*scale_h), int(w*scale_w), int(h*scale_h)])
                confidences.append(float(detection[4]))
                keypoints_raw = detection[5:].reshape(24, 3)
                keypoints_scaled = [[int(kp[0]*scale_w), int(kp[1]*scale_h), kp[2]] for kp in keypoints_raw]
                final_detections.append({'confidence': detection[4], 'keypoints': keypoints_scaled})

        indices = cv2.dnn.NMSBoxes(bboxes, confidences, 0.35, 0.45)
        nms_detections = []
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                nms_detections.append(final_detections[i])
        return nms_detections

# --- Main Logic ---

def collect_head_data(video_path, model_path, csv_output_path):
    print(f"Processing Head Data for: {video_path}")
    
    estimator = DogPoseEstimator(model_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    # Initialize HEAD Analyzer
    head_analyzer = HeadSequenceAnalyzer(history_length=30, fps=fps)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(csv_output_path), exist_ok=True)
    file_exists = os.path.isfile(csv_output_path)
    
    # Define Columns (Head Specific)
    fieldnames = [
        'video_file', 'frame_number', 
        'head_pitch_mean', 'head_roll_mean', 'head_roll_std', 'head_visibility_score',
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
        
        detections = estimator.predict_frame(frame)
        head_analyzer.update(detections)
        
        if frame_count % DATA_SAVE_INTERVAL == 0:
            feats = head_analyzer.get_features()
            row_data = {
                'video_file': os.path.basename(video_path),
                'frame_number': frame_count,
                **feats, # Unpack head features
                'manual_label': ''
            }
            writer.writerow(row_data)
            
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    csv_file.close()
    print("Done.")

if __name__ == "__main__":
    # Paths
    MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best.onnx')
    CSV_PATH = os.path.join(os.path.dirname(__file__), 'head_training_data.csv')
    VIDEO_PATH = './test/head_training/head_tilted/88.mp4' # Change this to your video
    
    collect_head_data(VIDEO_PATH, MODEL_PATH, CSV_PATH)