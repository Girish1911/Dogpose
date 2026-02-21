import collections
import numpy as np
import math
from pose_utils import get_keypoint, get_virtual_spine_ref

class HeadSequenceAnalyzer:
    """
    Analyzes Head position.
    ROBUST MODE:
    1. Tries to use Body-Relative angles (Elbows/Paws).
    2. Falls back to Horizon-Relative angles if body is missing (Close-ups).
    """
    def __init__(self, history_length=30, fps=30):
        self.history_length = history_length
        self.fps = max(1, fps)
        
        # --- History Buffers ---
        self.head_pitch_history = collections.deque(maxlen=self.history_length)
        self.head_roll_history = collections.deque(maxlen=self.history_length)
        self.visibility_history = collections.deque(maxlen=self.history_length)

    def _get_vector_angle(self, v1):
        """Returns angle of a vector in degrees."""
        return math.degrees(math.atan2(v1[1], v1[0]))

    def update(self, detections_in_frame):
        pitch = None
        roll = None 
        is_visible = False

        if (isinstance(detections_in_frame, list) and detections_in_frame and
            isinstance(detections_in_frame[0], dict) and 'keypoints' in detections_in_frame[0]):
            
            kps = detections_in_frame[0]['keypoints']
            
            # --- 1. Keypoints ---
            nose = get_keypoint(kps, "nose")
            withers = get_virtual_spine_ref(kps) # Requires Elbows
            tail_base = get_keypoint(kps, "tail_start")
            
            ear_l = get_keypoint(kps, "left_ear_base")
            ear_r = get_keypoint(kps, "right_ear_base")
            eye_l = get_keypoint(kps, "left_eye")
            eye_r = get_keypoint(kps, "right_eye")
            
            # --- 2. Calculate Pitch (Height) ---
            # LIMITATION: If we have no shoulders (withers), we CANNOT calculate Pitch.
            # We must default to 0.0 (Neutral) rather than guessing.
            if nose and withers:
                raw_diff = nose[1] - withers[1] 
                scale = 100.0 
                if tail_base:
                    scale = math.dist(withers, tail_base)
                pitch = raw_diff / scale
                is_visible = True
            elif (ear_l or eye_l): 
                # If we see a face but no body, Pitch is unknown.
                # We record 0.0 to allow Roll to still be trained.
                pitch = 0.0
                is_visible = True

            # --- 3. Calculate Roll (Tilt) ---
            
            # A. Define Head Vector (Left -> Right)
            head_vec = None
            if ear_l and ear_r:
                head_vec = (ear_r[0] - ear_l[0], ear_r[1] - ear_l[1])
            elif eye_l and eye_r:
                head_vec = (eye_r[0] - eye_l[0], eye_r[1] - eye_l[1])
            
            if head_vec:
                # B. Define Body Vertical Vector
                body_vertical_vec = None
                elbow_l = get_keypoint(kps, "front_left_elbow")
                elbow_r = get_keypoint(kps, "front_right_elbow")
                paw_l = get_keypoint(kps, "front_left_paw")
                paw_r = get_keypoint(kps, "front_right_paw")

                # Strategy 1: Full Limbs
                if elbow_l and elbow_r and paw_l and paw_r:
                    mid_elbow = ((elbow_l[0]+elbow_r[0])/2, (elbow_l[1]+elbow_r[1])/2)
                    mid_paw = ((paw_l[0]+paw_r[0])/2, (paw_l[1]+paw_r[1])/2)
                    body_vertical_vec = (mid_paw[0] - mid_elbow[0], mid_paw[1] - mid_elbow[1])
                # Strategy 2: Shoulders only (Perpendicular)
                elif elbow_l and elbow_r:
                     dx = elbow_r[0] - elbow_l[0]
                     dy = elbow_r[1] - elbow_l[1]
                     body_vertical_vec = (-dy, dx)
                
                # C. Calculate Angle
                angle_head = self._get_vector_angle(head_vec)
                
                if body_vertical_vec:
                    # Robust Calculation: Relative to Body
                    angle_body = self._get_vector_angle(body_vertical_vec)
                    diff = angle_head - angle_body
                    if diff > 180: diff -= 360
                    elif diff < -180: diff += 360
                    # Deviation from 90 degrees (Perpendicular)
                    roll = abs(abs(diff) - 90)
                else:
                    # FALLBACK Calculation: Relative to Horizon
                    # If no body, assume 0 degrees (Horizontal) is the baseline.
                    # Head vector should be 0 degrees (Horizontal).
                    # So simple angle of vector is the roll.
                    roll = abs(angle_head)
                    
                    # Correction: If angle is like 179 (upside down) or -179.
                    if roll > 90:
                        roll = abs(180 - roll)
                
                is_visible = True

        self.head_pitch_history.append(pitch)
        self.head_roll_history.append(roll)
        self.visibility_history.append(is_visible)

    def get_features(self):
        """
        Returns numerical features for ML training.
        """
        valid_pitch = [p for p in self.head_pitch_history if p is not None]
        valid_roll = [r for r in self.head_roll_history if r is not None]
        
        mean_pitch = 0.0
        mean_roll = 0.0
        std_roll = 0.0
        
        if valid_pitch:
            mean_pitch = np.mean(valid_pitch)
            
        if valid_roll:
            mean_roll = np.mean(valid_roll)
            std_roll = np.std(valid_roll)

        return {
            "head_pitch_mean": mean_pitch,
            "head_roll_mean": mean_roll,     
            "head_roll_std": std_roll,
            "head_visibility_score": len(valid_pitch) / self.history_length
        }