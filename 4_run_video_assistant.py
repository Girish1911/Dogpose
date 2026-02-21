import cv2
import torch
import joblib
import numpy as np
import os
from ultralytics import YOLO
from visualize_ears_new import DogLandmarkNet, load_landmark_model, predict_on_crop 
from ear_analyzer_new import EarSequenceAnalyzer 

# --- CONFIGURATION ---
MODEL_PATH = r"C:\Users\ADMIN\Documents\Dogpose\models\dog_face_landmark_v2_mse.pth"
RF_MODEL_PATH = "dog_ear_behavior_rf.pkl"
VIDEO_PATH = './test/11.mp4'  # Put your test video here
OUTPUT_DIR = './result'

# Dictionary mapping your numeric labels to text
BEHAVIOR_LABELS = {
    0: "Straight / Alert",
    1: "Relaxed",
    2: "Pinned / Scared"
}

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cpu")
    
    # 1. Load All Models
    print("Loading AI Models...")
    landmark_net = load_landmark_model(MODEL_PATH, device)
    detector = YOLO("yolov8n.pt")
    try:
        behavior_rf = joblib.load(RF_MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: {RF_MODEL_PATH} not found. Run script 3 first!")
        return

    # 2. Setup Video and Analyzer
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width, height = int(cap.get(3)), int(cap.get(4))
    
    out_path = os.path.join(OUTPUT_DIR, f"final_output_{os.path.basename(VIDEO_PATH)}")
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    ear_analyzer = EarSequenceAnalyzer(history_length=30, fps=fps)

    print("Processing video... Press 'q' to stop.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # Detect Face
        results = detector.predict(frame, classes=[16], verbose=False)
        current_behavior = "Analyzing..."
        
        if len(results[0].boxes) > 0:
            box = results[0].boxes.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, box)
            bbox = (x1, y1, x2 - x1, y2 - y1)
            
            # Extract Landmarks
            landmarks = predict_on_crop(landmark_net, frame, bbox, device)
            
            if landmarks:
                # Update history buffers with new points
                ear_analyzer.update(landmarks)
                
                # Get engineered features for the current frame
                feats = ear_analyzer.get_features()
                
                # Only predict if the model has a decent view of the ears
                if feats['ear_visibility_score'] > 0.1:
                    # Convert dictionary values to a list in the exact order the model expects
                    feature_array = np.array([[
                        feats['ear_angle_mean'], 
                        feats['ear_angle_std'], 
                        feats['ear_symmetry_mean'], 
                        feats['ear_span_ratio'], 
                        feats['ear_visibility_score']
                    ]])
                    
                    # Predict using Random Forest
                    pred_label = behavior_rf.predict(feature_array)[0]
                    current_behavior = BEHAVIOR_LABELS.get(pred_label, "Unknown")
                else:
                    current_behavior = "Ears Not Visible"

                # Draw Face Box and Landmarks
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                for pt in landmarks:
                    cv2.circle(frame, pt, 2, (0, 0, 150), -1)
                
                # Draw Behavior Text Above the Dog
                cv2.putText(frame, f"Behavior: {current_behavior}", (x1, max(30, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        out.write(frame)
        cv2.imshow('PetAssistant - Live Behavior Analysis', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! Final video saved to {out_path}")

if __name__ == "__main__":
    main()