import cv2
import numpy as np
import onnxruntime as ort
import os

# --- CONFIGURATION ---
# Path to your ONNX model
MODEL_PATH = 'models/best.onnx'
# Video to debug
VIDEO_PATH = './test/head_training/head_tilted/82.mp4'
# Output folder
OUTPUT_DIR = './result/visualization'

# --- DRAWING SETTINGS ---
# specific colors for different body parts to make debugging easy
SKELETON_GROUPS = {
    "spine_head": {
        "connections": [(22, 12), (22, 23), (23, 17), (17, 16)], 
        "color": (255, 0, 255) # Magenta
    },
    "limbs": {
        "connections": [(22, 2), (2, 1), (1, 0), (22, 8), (8, 7), (7, 6), (12, 5), (5, 4), (4, 3), (12, 11), (11, 10), (10, 9)], 
        "color": (0, 255, 0) # Green
    },
    "tail": {
        "connections": [(12, 13)], 
        "color": (0, 255, 255) # Yellow
    },
    "ears": {
        "connections": [(14, 18), (15, 19)], 
        "color": (255, 0, 0) # Blue (Critical for your next step)
    }
}

# Distinct colors for the numbers (0-23)
KPT_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255), 
    (192, 192, 192), (128, 128, 128), (128, 0, 0), (128, 128, 0), (0, 128, 0), (128, 0, 128), 
    (0, 128, 128), (0, 0, 128), (255, 165, 0), (255, 192, 203), (173, 216, 230), (75, 0, 130), 
    (124, 252, 0), (255, 215, 0), (210, 105, 30), (255, 127, 80), (100, 149, 237), (221, 160, 221)
]

class DogPoseVisualizer:
    def __init__(self, onnx_model_path):
        if not os.path.exists(onnx_model_path):
            raise FileNotFoundError(f"Model not found at: {onnx_model_path}")
        print("Loading ONNX model...")
        self.session = ort.InferenceSession(onnx_model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = (640, 640)

    def preprocess(self, image):
        self.original_h, self.original_w = image.shape[:2]
        resized_image = cv2.resize(image, self.input_shape)
        rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        normalized_image = rgb_image.astype(np.float32) / 255.0
        transposed_image = np.transpose(normalized_image, (2, 0, 1))
        return np.expand_dims(transposed_image, axis=0)

    def predict_frame(self, frame):
        input_tensor = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        output_data = outputs[0][0].T
        
        bboxes, confidences, final_detections = [], [], []
        scale_w = self.original_w / self.input_shape[1]
        scale_h = self.original_h / self.input_shape[0]

        # 1. Filter by Confidence
        for detection in output_data:
            if detection[4] > 0.35: 
                x_c, y_c, w, h = detection[:4]
                bboxes.append([int((x_c - w/2) * scale_w), int((y_c - h/2) * scale_h), int(w * scale_w), int(h * scale_h)])
                confidences.append(float(detection[4]))
                
                keypoints_raw = detection[5:].reshape(24, 3)
                keypoints_scaled = [[int(kp[0]*scale_w), int(kp[1]*scale_h), kp[2]] for kp in keypoints_raw]
                
                final_detections.append({'bbox': bboxes[-1], 'keypoints': keypoints_scaled})

        # 2. Apply NMS (Non-Maximum Suppression) to remove duplicate boxes
        indices = cv2.dnn.NMSBoxes(bboxes, confidences, 0.35, 0.45)
        
        nms_detections = []
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                nms_detections.append(final_detections[i])
        
        return nms_detections

    def draw_debug_visuals(self, image, detections):
        for det in detections:
            # A. Draw Skeleton Lines
            for group_name, group_data in SKELETON_GROUPS.items():
                for start_idx, end_idx in group_data["connections"]:
                    if start_idx < len(det['keypoints']) and end_idx < len(det['keypoints']):
                        kp_start = det['keypoints'][start_idx]
                        kp_end = det['keypoints'][end_idx]
                        
                        # Only draw if both points are confident enough
                        if kp_start[2] > 0.35 and kp_end[2] > 0.35:
                            cv2.line(image, (kp_start[0], kp_start[1]), (kp_end[0], kp_end[1]), group_data["color"], 2)

            # B. Draw Keypoint Numbers
            for i, (x, y, conf) in enumerate(det['keypoints']):
                if conf > 0.35:
                    # Draw a small circle
                    cv2.circle(image, (x, y), 3, KPT_COLORS[i % len(KPT_COLORS)], -1)
                    # Draw the number slightly offset
                    cv2.putText(image, str(i), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, KPT_COLORS[i % len(KPT_COLORS)], 1)
        
        return image

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    visualizer = DogPoseVisualizer(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        print(f"Error opening video: {VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    output_filename = f"debug_{os.path.basename(VIDEO_PATH)}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Processing video... Output will be saved to: {output_path}")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        detections = visualizer.predict_frame(frame)
        debug_frame = visualizer.draw_debug_visuals(frame, detections)
        
        # Add frame count for reference
        cv2.putText(debug_frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        out.write(debug_frame)
        cv2.imshow('Pose Debugger', debug_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()