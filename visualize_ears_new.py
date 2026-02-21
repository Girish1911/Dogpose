import cv2
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V3_Large_Weights
import numpy as np
import os
import math
from ultralytics import YOLO
# Assumes ear_analyzer.py is in the same directory, or adjust imports
from ear_analyzer_new import IDX_NOSE, IDX_L_BASE, IDX_L_TIP, IDX_R_BASE, IDX_R_TIP

# --- CONFIGURATION ---
MODEL_PATH = r"C:\Users\ADMIN\Documents\Dogpose\models\dog_face_landmark_v2_mse.pth"
VIDEO_PATH = './test/11.mp4' 
OUTPUT_DIR = './result/visualization'
USE_RGB = False

# --- MODEL ARCHITECTURE ---
class DogLandmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        self.backbone = base.features
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(960, 512, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 46, 1),
            nn.Upsample(size=(64, 64), mode='bilinear', align_corners=False)
        )
    def forward(self, x):
        x = self.backbone(x)
        x = self.deconv(x)
        return x

def load_landmark_model(model_path, device):
    model = DogLandmarkNet()
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

def predict_on_crop(model, full_image, bbox, device):
    x, y, w, h = bbox
    face_img = full_image[y:y+h, x:x+w]
    if face_img.size == 0: return None
        
    proc_face = face_img if not USE_RGB else cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(proc_face, (224, 224))
    
    img_tensor = torch.tensor(face_resized).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        raw_heatmaps = model(img_tensor).cpu().numpy()[0]

    kpts = []
    scale_x, scale_y = w / 64, h / 64
    for i in range(46):
        hm = raw_heatmaps[i]
        py, px = np.unravel_index(np.argmax(hm), hm.shape)
        kpts.append((int(px * scale_x) + x, int(py * scale_y) + y))
    return kpts

def draw_ear_geometry(frame, landmarks):
    if not landmarks or len(landmarks) < 46: return frame
    
    nose = landmarks[IDX_NOSE]
    ear_L_base = landmarks[IDX_L_BASE]
    ear_R_base = landmarks[IDX_R_BASE]
    ear_L_tip = landmarks[IDX_L_TIP]
    ear_R_tip = landmarks[IDX_R_TIP]

    # Draw all points faintly
    for pt in landmarks:
        cv2.circle(frame, pt, 2, (0, 0, 150), -1)
    
    # --- LEFT EAR ---
    cv2.line(frame, ear_L_base, nose, (0, 255, 255), 2) # Yellow ref line
    cv2.line(frame, ear_L_base, ear_L_tip, (255, 255, 0), 2) # Cyan ear line
    
    vec_ref = np.array([nose[0]-ear_L_base[0], nose[1]-ear_L_base[1]])
    vec_ear = np.array([ear_L_tip[0]-ear_L_base[0], ear_L_tip[1]-ear_L_base[1]])
    norm_ref, norm_ear = np.linalg.norm(vec_ref), np.linalg.norm(vec_ear)
    
    if norm_ref > 0 and norm_ear > 0:
        cos_angle = np.dot(vec_ref, vec_ear) / (norm_ref * norm_ear)
        angle = math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))
        status = "FWD" if angle < 60 else "BACK" if angle > 100 else "SIDE"
        cv2.putText(frame, f"L: {status} ({int(angle)})", (ear_L_base[0]-20, ear_L_base[1]-20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # --- RIGHT EAR ---
    cv2.line(frame, ear_R_base, nose, (0, 255, 255), 2)
    cv2.line(frame, ear_R_base, ear_R_tip, (255, 255, 0), 2)
    
    vec_ref = np.array([nose[0]-ear_R_base[0], nose[1]-ear_R_base[1]])
    vec_ear = np.array([ear_R_tip[0]-ear_R_base[0], ear_R_tip[1]-ear_R_base[1]])
    norm_ref, norm_ear = np.linalg.norm(vec_ref), np.linalg.norm(vec_ear)
    
    if norm_ref > 0 and norm_ear > 0:
        cos_angle = np.dot(vec_ref, vec_ear) / (norm_ref * norm_ear)
        angle = math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))
        cv2.putText(frame, f"R: {int(angle)}", (ear_R_base[0]+10, ear_R_base[1]-20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return frame

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    device = torch.device("cpu")
    landmark_net = load_landmark_model(MODEL_PATH, device)
    detector = YOLO("yolov8n.pt")
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(5) or 30
    
    output_path = os.path.join(OUTPUT_DIR, f"ear_debug_{os.path.basename(VIDEO_PATH)}")
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    print(f"Checking Ears... Output: {output_path}")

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
            
            # 2. Get Landmarks
            landmarks = predict_on_crop(landmark_net, frame, bbox, device)
            
            # 3. Draw Geometry
            frame = draw_ear_geometry(frame, landmarks)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        out.write(frame)
        cv2.imshow('Ear Debugger', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()