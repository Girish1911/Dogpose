import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V3_Large_Weights
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from ultralytics import YOLO  # Make sure to: pip install ultralytics

# --- CONFIGURATION ---
CONFIDENCE_THRESHOLD = 0.0
USE_RGB = False 

# --- MODEL ARCHITECTURE ---
class DogLandmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        self.backbone = base.features
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(960, 512, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 46, 1),
            nn.Upsample(size=(64, 64), mode='bilinear', align_corners=False)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.deconv(x)
        return x

# --- HELPER FUNCTIONS ---

def load_model(model_path, device):
    model = DogLandmarkNet()
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

def predict_on_crop(model, full_image, bbox, device):
    x, y, w, h = bbox
    face_img = full_image[y:y+h, x:x+w]
    if face_img.size == 0:
        return None, None
        
    proc_face = face_img if not USE_RGB else cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(proc_face, (224, 224))
    
    img_tensor = torch.tensor(face_resized).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        raw_heatmaps = model(img_tensor).cpu().numpy()[0]

    kpts = []
    hm_size = 64
    scale_x, scale_y = w / hm_size, h / hm_size

    for i in range(46):
        hm = raw_heatmaps[i]
        py, px = np.unravel_index(np.argmax(hm), hm.shape)
        kpts.append((int(px * scale_x) + x, int(py * scale_y) + y))

    return kpts, np.sum(raw_heatmaps, axis=0)

def visualize_result(img, kpts, debug_heatmap, bbox=None, save_path="result_face.png"):
    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    if kpts:
        xs, ys = zip(*kpts)
        plt.scatter(xs, ys, s=30, c='red', edgecolors='white')
    
    if bbox:
        x, y, w, h = bbox
        plt.gca().add_patch(plt.Rectangle((x, y), w, h, lw=2, ec='yellow', fc='none'))
    
    plt.title("Prediction")
    plt.subplot(1, 2, 2)
    plt.imshow(debug_heatmap, cmap='jet')
    plt.title("Heatmap")
    plt.savefig(save_path)
    plt.show()
    print(f"Saved to {save_path}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    MODEL_PATH = r"C:\Users\ADMIN\Documents\Dogpose\models\dog_face_landmark_v2_mse.pth"
    TEST_IMG = r"C:\Users\ADMIN\Documents\Dogpose\test\4.jpg"
    device = torch.device("cpu")

    try:
        # 1. Load Models
        net = load_model(MODEL_PATH, device)
        detector = YOLO("yolov8n.pt") # Auto-downloads on first run
        
        # 2. Robust Image Load
        file_bytes = np.fromfile(TEST_IMG, dtype=np.uint8)
        full_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if full_img is None:
            raise ValueError("Could not read image.")

        # 3. Auto-Detect Dog (Class 16 is Dog in COCO)
        results = detector.predict(full_img, conf=0.5, classes=[16], verbose=False)
        
        if len(results[0].boxes) > 0:
            # Use the first dog found
            b = results[0].boxes.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, b)
            bbox = (x1, y1, x2 - x1, y2 - y1)
            
            landmarks, heatmap = predict_on_crop(net, full_img, bbox, device)
            visualize_result(full_img, landmarks, heatmap, bbox)
        else:
            print("No dog detected. Falling back to manual selection...")
            bbox = cv2.selectROI("Select Face", full_img)
            cv2.destroyAllWindows()
            if bbox[2] > 0:
                landmarks, heatmap = predict_on_crop(net, full_img, bbox, device)
                visualize_result(full_img, landmarks, heatmap, bbox)

    except Exception as e:
        print(f"Error: {e}")