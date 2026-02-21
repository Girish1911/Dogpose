import cv2
import numpy as np
import onnxruntime as ort
import os
import math

# --- CONFIGURATION ---
MODEL_PATH = 'models/best.onnx'
VIDEO_PATH = './test/head_training/head_high/19.mp4' # Replace with a video showing ears
OUTPUT_DIR = './result/visualization'

class EarVisualizer:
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
        scale_w = self.original_w / 640
        scale_h = self.original_h / 640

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

    def draw_ear_geometry(self, frame, detections):
        for det in detections:
            kps = det['keypoints']
            
            # Keypoints
            nose = kps[16]
            ear_L_base = kps[14]
            ear_R_base = kps[15]
            ear_L_tip = kps[18]
            ear_R_tip = kps[19]
            
            # --- LEFT EAR ANALYSIS ---
            if nose[2] > 0.35 and ear_L_base[2] > 0.35:
                # 1. Reference Vector (Base -> Nose) [YELLOW]
                # This defines "Forward" regardless of snout length
                cv2.line(frame, (ear_L_base[0], ear_L_base[1]), (nose[0], nose[1]), (0, 255, 255), 2)
                
                if ear_L_tip[2] > 0.35:
                    # 2. Ear Vector (Base -> Tip) [CYAN]
                    cv2.line(frame, (ear_L_base[0], ear_L_base[1]), (ear_L_tip[0], ear_L_tip[1]), (255, 255, 0), 2)
                    
                    # 3. Quick Math for Debugging (Dot Product)
                    # Are they pointing same way or opposite?
                    vec_ref = np.array([nose[0]-ear_L_base[0], nose[1]-ear_L_base[1]])
                    vec_ear = np.array([ear_L_tip[0]-ear_L_base[0], ear_L_tip[1]-ear_L_base[1]])
                    
                    # Normalize
                    norm_ref = np.linalg.norm(vec_ref)
                    norm_ear = np.linalg.norm(vec_ear)
                    
                    if norm_ref > 0 and norm_ear > 0:
                        cos_angle = np.dot(vec_ref, vec_ear) / (norm_ref * norm_ear)
                        angle = math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))
                        
                        # VISUAL TEXT
                        status = "???"
                        if angle < 60: status = "FWD"  # Pricked
                        elif angle > 100: status = "BACK" # Pinned
                        else: status = "SIDE"
                        
                        cv2.putText(frame, f"L: {status} ({int(angle)})", 
                                  (ear_L_base[0]-20, ear_L_base[1]-20), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # --- RIGHT EAR ANALYSIS ---
            if nose[2] > 0.35 and ear_R_base[2] > 0.35:
                cv2.line(frame, (ear_R_base[0], ear_R_base[1]), (nose[0], nose[1]), (0, 255, 255), 2)
                
                if ear_R_tip[2] > 0.35:
                    cv2.line(frame, (ear_R_base[0], ear_R_base[1]), (ear_R_tip[0], ear_R_tip[1]), (255, 255, 0), 2)
                    
                    vec_ref = np.array([nose[0]-ear_R_base[0], nose[1]-ear_R_base[1]])
                    vec_ear = np.array([ear_R_tip[0]-ear_R_base[0], ear_R_tip[1]-ear_R_base[1]])
                    
                    norm_ref = np.linalg.norm(vec_ref)
                    norm_ear = np.linalg.norm(vec_ear)
                    
                    if norm_ref > 0 and norm_ear > 0:
                        cos_angle = np.dot(vec_ref, vec_ear) / (norm_ref * norm_ear)
                        angle = math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))
                        
                        cv2.putText(frame, f"R: {int(angle)}", 
                                  (ear_R_base[0]+10, ear_R_base[1]-20), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return frame

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    visualizer = EarVisualizer(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    output_path = os.path.join(OUTPUT_DIR, f"ear_debug_{os.path.basename(VIDEO_PATH)}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Checking Ears... Output: {output_path}")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_count += 1
        
        detections = visualizer.predict_frame(frame)
        debug_frame = visualizer.draw_ear_geometry(frame, detections)
        
        # DRAW FRAME COUNTER
        cv2.putText(debug_frame, f"Frame: {frame_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        out.write(debug_frame)
        cv2.imshow('Ear Debugger', debug_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()