import cv2
import numpy as np
import onnxruntime as ort
import csv
import os
import sys

# --- PATH HACK: Allow importing from parent directory ---
# This adds the parent folder ("Dogpose") to Python's search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from wag_analyzer import WagSequenceAnalyzer
from stiff_tail_analyzer import StiffTailSequenceAnalyzer
from pose_utils import KEYPOINT_DICT

# --- SETTINGS ---
DATA_SAVE_INTERVAL = 5 

class DogPoseEstimator:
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
            if detection[4] > 0.35: # Confidence Threshold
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

# --- Main Data Collection Logic ---

def collect_training_data(video_path, model_path, csv_output_path):
    print(f"Processing: {video_path}")
    
    estimator = DogPoseEstimator(model_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    wag_analyzer = WagSequenceAnalyzer(history_length=30, fps=fps)
    stiff_analyzer = StiffTailSequenceAnalyzer(history_length=30, fps=fps)
    
    file_exists = os.path.isfile(csv_output_path)
    
    # Define columns (Added tail_tip_height_mean)
    fieldnames = [
        'video_file', 'frame_number', 
        'tail_lateral_power', 'tail_lateral_freq', 'tail_vertical_power', 
        'spine_sway_power', 'limb_energy', 'body_bounce_power',
        'tail_spine_angle_mean', 'tail_spine_angle_std', 'tail_tip_height_mean', 'tail_visibility_score',
        'manual_label' 
    ]
    
    try:
        csv_file = open(csv_output_path, 'a', newline='')
    except PermissionError:
        print(f"\nCRITICAL ERROR: Could not open '{csv_output_path}'. File is open in another program.")
        return

    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    
    if not file_exists:
        writer.writeheader()
        print(f"Created new CSV: {csv_output_path}")
    else:
        print(f"Appending to existing CSV: {csv_output_path}")

    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        
        detections = estimator.predict_frame(frame)
        
        wag_analyzer.update(detections)
        stiff_analyzer.update(detections)
        
        if frame_count % DATA_SAVE_INTERVAL == 0:
            wag_feats = wag_analyzer.get_features()
            stiff_feats = stiff_analyzer.get_features()
            
            row_data = {
                'video_file': os.path.basename(video_path),
                'frame_number': frame_count,
                **wag_feats,   
                **stiff_feats, 
                'manual_label': ''
            }
            
            writer.writerow(row_data)
            
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    csv_file.close()
    print("Done.")

if __name__ == "__main__":
    # Pointing to the NEW /models directory
    # .. means "Go up one level"
    MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best.onnx')
    
    # Save CSV in the SAME folder as this script (training_dev)
    CSV_PATH = os.path.join(os.path.dirname(__file__), 'tail_training_data.csv')
    
    VIDEO_PATH = './test/running/54.mp4' 
    
    collect_training_data(VIDEO_PATH, MODEL_PATH, CSV_PATH)