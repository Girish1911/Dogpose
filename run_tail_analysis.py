import cv2
import numpy as np
import onnxruntime as ort
import joblib
import pandas as pd
import collections
import os
from wag_analyzer import WagSequenceAnalyzer
from stiff_tail_analyzer import StiffTailSequenceAnalyzer
from pose_utils import KEYPOINT_DICT

# --- CONFIGURATION ---
# Path to your trained Random Forest model (Now in /models)
MODEL_PATH = 'models/dog_tail_model.pkl' 
# Path to your YOLO ONNX model (Now in /models)
ONNX_MODEL_PATH = 'models/best.onnx'
# Video to test
VIDEO_PATH = './test/running/54.mp4'
# Output Directory for saved results
OUTPUT_DIR = r"C:\Users\ADMIN\Documents\Dogpose\result\tail_analysis"

class DogPoseEstimator:
    """Minimal Pose Estimator for Inference"""
    def __init__(self, onnx_model_path):
        self.session = ort.InferenceSession(onnx_model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = (640, 640)
        # Colors for drawing
        self.colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255)]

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

    def draw_skeleton(self, frame, detections):
        for det in detections:
            kps = det['keypoints']
            # Draw simple stick figure for visual feedback
            # Tail
            if kps[12][2] > 0.3 and kps[13][2] > 0.3:
                cv2.line(frame, (kps[12][0], kps[12][1]), (kps[13][0], kps[13][1]), (0, 255, 255), 4)
            # Spine
            if kps[22][2] > 0.3 and kps[12][2] > 0.3:
                cv2.line(frame, (kps[22][0], kps[22][1]), (kps[12][0], kps[12][1]), (255, 0, 255), 2)
        return frame

def run_inference():
    print("Loading AI Model...")
    try:
        clf = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("Error: Model file not found. Run train_model.py first.")
        return
    
    print("Initializing Video...")
    estimator = DogPoseEstimator(ONNX_MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    # --- Setup Video Writer ---
    if not os.path.exists(OUTPUT_DIR):
        try:
            os.makedirs(OUTPUT_DIR)
            print(f"Created output directory: {OUTPUT_DIR}")
        except OSError as e:
            print(f"Error creating directory: {e}")
            return

    video_name = os.path.basename(VIDEO_PATH)
    output_path = os.path.join(OUTPUT_DIR, f"analyzed_{video_name}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # or 'XVID'
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    print(f"Writing output video to: {output_path}")
    
    wag_analyzer = WagSequenceAnalyzer(history_length=30, fps=fps)
    stiff_analyzer = StiffTailSequenceAnalyzer(history_length=30, fps=fps)
    
    # Feature columns MUST match training exactly
    feature_cols = [
        'tail_lateral_power', 'tail_lateral_freq', 'tail_vertical_power', 
        'spine_sway_power', 'limb_energy', 'body_bounce_power',
        'tail_spine_angle_mean', 'tail_spine_angle_std', 
        'tail_tip_height_mean', 'tail_visibility_score'
    ]

    # --- Statistics Tracking ---
    behavior_counts = collections.Counter()
    behavior_confidences = collections.defaultdict(list)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 1. Detect
        detections = estimator.predict_frame(frame)
        
        # 2. Update Analyzers
        wag_analyzer.update(detections)
        stiff_analyzer.update(detections)
        
        # 3. Predict (Every frame)
        current_features = wag_analyzer.get_features()
        current_features.update(stiff_analyzer.get_features())
        
        # Check if we have enough visibility to even guess
        if current_features['tail_visibility_score'] < 0.1:
            prediction = "No Tail Tracked"
            confidence = 0.0
            probs = None
        else:
            # Create DataFrame for prediction
            input_df = pd.DataFrame([current_features], columns=feature_cols)
            input_df = input_df.fillna(0)
            
            # Predict
            prediction = clf.predict(input_df)[0]
            probs = clf.predict_proba(input_df)[0]
            confidence = np.max(probs)

            # Track Statistics (Ignore 'No Tail Tracked' for final verdict)
            behavior_counts[prediction] += 1
            behavior_confidences[prediction].append(confidence)
        
        # 4. Visualization
        if detections:
            frame = estimator.draw_skeleton(frame, detections)
            
        # Draw Box and Text
        cv2.rectangle(frame, (10, 10), (450, 150), (0, 0, 0), -1)
        
        color = (0, 255, 0)
        if "stiff" in prediction or "tucked" in prediction: color = (0, 165, 255) # Orange
        if "neutral" in prediction: color = (200, 200, 200) # Gray
        if "No Tail" in prediction: color = (0, 0, 255) # Red

        cv2.putText(frame, f"AI: {prediction.upper()}", (30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        if probs is not None:
            cv2.putText(frame, f"Conf: {confidence*100:.1f}%", (30, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            
            # Show top 2 probabilities for debugging
            classes = clf.classes_
            top_indices = np.argsort(probs)[::-1][:2]
            debug_text = f"Alt: {classes[top_indices[1]]} ({probs[top_indices[1]]*100:.0f}%)"
            cv2.putText(frame, debug_text, (200, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        # Write to video file
        out.write(frame)
        cv2.imshow('AI Dog Behavior', frame)
        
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
        print("Verdict: Inconclusive (No sustainable tail tracking found).")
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