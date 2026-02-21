import cv2
import numpy as np
import onnxruntime as ort
import joblib
import pandas as pd
import collections
import os
from head_analyzer import HeadSequenceAnalyzer
from pose_utils import KEYPOINT_DICT

# --- CONFIGURATION ---
MODEL_PATH = 'models/dog_head_model.pkl' 
ONNX_MODEL_PATH = 'models/best.onnx'
VIDEO_PATH = './test/head_training/head_high/22.mp4' # Change to a video with head movement
OUTPUT_DIR = r"C:\Users\ADMIN\Documents\Dogpose\result\head_analysis"

class DogPoseEstimator:
    def __init__(self, onnx_model_path):
        if not os.path.exists(onnx_model_path):
            raise FileNotFoundError(f"Model not found at: {onnx_model_path}")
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
                final_detections.append({'bbox': bboxes[-1], 'keypoints': keypoints_scaled})

        indices = cv2.dnn.NMSBoxes(bboxes, confidences, 0.35, 0.45)
        nms_detections = []
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                nms_detections.append(final_detections[i])
        return nms_detections

    def draw_head_geometry(self, frame, detections):
        """Draws visual guides for what the Head Model is looking at"""
        for det in detections:
            kps = det['keypoints']
            
            # 1. Pitch Line (Nose to Shoulders)
            # 16: Nose, 2/8: Elbows (approx Withers)
            nose = kps[16]
            elbow_l = kps[2]
            elbow_r = kps[8]
            
            if nose[2] > 0.35:
                # Draw Nose
                cv2.circle(frame, (nose[0], nose[1]), 5, (0, 0, 255), -1) # Red Nose
                
                if elbow_l[2] > 0.35 and elbow_r[2] > 0.35:
                    # Draw Virtual Withers
                    mid_x = int((elbow_l[0] + elbow_r[0]) / 2)
                    mid_y = int((elbow_l[1] + elbow_r[1]) / 2)
                    cv2.circle(frame, (mid_x, mid_y), 5, (255, 0, 255), -1) # Magenta Shoulders
                    cv2.line(frame, (nose[0], nose[1]), (mid_x, mid_y), (255, 0, 255), 2)

            # 2. Roll Line (Ear to Ear)
            ear_l = kps[14]
            ear_r = kps[15]
            if ear_l[2] > 0.35 and ear_r[2] > 0.35:
                cv2.line(frame, (ear_l[0], ear_l[1]), (ear_r[0], ear_r[1]), (255, 255, 0), 2) # Cyan Ear Line

        return frame

def run_inference():
    print("Loading Head AI Model...")
    try:
        clf = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}.")
        return
    
    print("Initializing Video...")
    estimator = DogPoseEstimator(ONNX_MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    # --- Setup Video Writer ---
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    video_name = os.path.basename(VIDEO_PATH)
    output_path = os.path.join(OUTPUT_DIR, f"head_analyzed_{video_name}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    print(f"Writing output to: {output_path}")
    
    head_analyzer = HeadSequenceAnalyzer(history_length=30, fps=fps)
    
    # Feature columns MUST match training exactly
    feature_cols = [
        'head_pitch_mean', 
        'head_roll_mean', 
        'head_roll_std', 
        'head_visibility_score'
    ]

    # --- Statistics Tracking ---
    behavior_counts = collections.Counter()
    behavior_confidences = collections.defaultdict(list)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        detections = estimator.predict_frame(frame)
        head_analyzer.update(detections)
        
        current_features = head_analyzer.get_features()
        
        prediction = "Unknown"
        confidence = 0.0
        
        # Check visibility
        if current_features['head_visibility_score'] > 0.1:
            input_df = pd.DataFrame([current_features], columns=feature_cols)
            input_df = input_df.fillna(0)
            
            prediction = clf.predict(input_df)[0]
            probs = clf.predict_proba(input_df)[0]
            confidence = np.max(probs)

            # Track Statistics
            behavior_counts[prediction] += 1
            behavior_confidences[prediction].append(confidence)
        else:
            prediction = "Searching..."
        
        # Visualization
        if detections:
            frame = estimator.draw_head_geometry(frame, detections)
            
        # Draw UI
        cv2.rectangle(frame, (10, 10), (400, 120), (0, 0, 0), -1)
        
        color = (255, 255, 255)
        if prediction == "high": color = (0, 255, 0)      # Green
        elif prediction == "low": color = (0, 0, 255)     # Red
        elif prediction == "tilted": color = (0, 255, 255)# Yellow
        
        cv2.putText(frame, f"HEAD: {prediction.upper()}", (30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(frame, f"Conf: {confidence*100:.1f}%", (30, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        out.write(frame)
        cv2.imshow('Head Analysis', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # --- FINAL VERDICT REPORT ---
    print("\n" + "="*50)
    print(f"ANALYSIS COMPLETE: {os.path.basename(VIDEO_PATH)}")
    print("="*50)
    
    if not behavior_counts:
        print("Verdict: Inconclusive (No sustainable head tracking found).")
    else:
        # Get the winner
        most_common = behavior_counts.most_common(1)[0]
        winner_behavior = most_common[0]
        winner_count = most_common[1]
        
        total_valid_frames = sum(behavior_counts.values())
        consistency = (winner_count / total_valid_frames) * 100
        avg_confidence = np.mean(behavior_confidences[winner_behavior]) * 100
        
        print(f"PRIMARY VERDICT:  {winner_behavior.upper()}")
        print(f"Avg Confidence:   {avg_confidence:.1f}%")
        print(f"Consistency:      {consistency:.1f}% of tracked frames")
        
        print("\n--- Detailed Breakdown ---")
        for behavior, count in behavior_counts.most_common():
            pct = (count / total_valid_frames) * 100
            conf = np.mean(behavior_confidences[behavior]) * 100
            print(f"  {behavior:<15} : {pct:>5.1f}%  (Avg Conf: {conf:.1f}%)")
            
    print("="*50)
    print(f"Video saved to: {output_path}")

if __name__ == "__main__":
    run_inference()