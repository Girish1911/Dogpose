import collections
import numpy as np
import math
from pose_utils import get_keypoint

class EarSequenceAnalyzer:
    """
    Analyzes Ear Orientation relative to the Nose.
    Features:
    1. Angle: Forward vs Backward.
    2. Span Ratio: Converging (Alert) vs Diverging (Neutral).
    """
    def __init__(self, history_length=30, fps=30):
        self.history_length = history_length
        self.fps = max(1, fps)
        
        # --- History Buffers ---
        self.ear_angle_history = collections.deque(maxlen=self.history_length)
        self.ear_symmetry_history = collections.deque(maxlen=self.history_length)
        self.ear_span_ratio_history = collections.deque(maxlen=self.history_length) # NEW
        self.visibility_history = collections.deque(maxlen=self.history_length)

    def _calculate_angle(self, base, tip, nose):
        """
        Calculates angle between Vector(Base->Nose) and Vector(Base->Tip).
        0 deg = Tip pointing straight at nose.
        180 deg = Tip pointing straight back.
        """
        vec_ref = np.array([nose[0] - base[0], nose[1] - base[1]])
        vec_ear = np.array([tip[0] - base[0], tip[1] - base[1]])
        
        norm_ref = np.linalg.norm(vec_ref)
        norm_ear = np.linalg.norm(vec_ear)
        
        if norm_ref < 1e-6 or norm_ear < 1e-6: return None
            
        dot_product = np.dot(vec_ref, vec_ear)
        cos_angle = dot_product / (norm_ref * norm_ear)
        angle_rad = math.acos(np.clip(cos_angle, -1.0, 1.0))
        return math.degrees(angle_rad)

    def update(self, detections_in_frame):
        avg_angle = None
        symmetry = None 
        span_ratio = None # NEW
        is_visible = False

        if (isinstance(detections_in_frame, list) and detections_in_frame and
            isinstance(detections_in_frame[0], dict) and 'keypoints' in detections_in_frame[0]):
            
            kps = detections_in_frame[0]['keypoints']
            
            nose = get_keypoint(kps, "nose")
            ear_L_base = get_keypoint(kps, "left_ear_base")
            ear_R_base = get_keypoint(kps, "right_ear_base")
            ear_L_tip = get_keypoint(kps, "left_ear_tip")
            ear_R_tip = get_keypoint(kps, "right_ear_tip")
            
            # 1. Angles
            angles = []
            if nose and ear_L_base and ear_L_tip:
                a = self._calculate_angle(ear_L_base, ear_L_tip, nose)
                if a: angles.append(a)
            if nose and ear_R_base and ear_R_tip:
                a = self._calculate_angle(ear_R_base, ear_R_tip, nose)
                if a: angles.append(a)
            
            if len(angles) > 0:
                avg_angle = np.mean(angles)
                is_visible = True
                if len(angles) == 2:
                    symmetry = abs(angles[0] - angles[1])
                else:
                    symmetry = 0.0

            # 2. Span Ratio (Convergence Check)
            # Solves "Up & Sideways" vs "Up & Forward"
            if ear_L_base and ear_R_base and ear_L_tip and ear_R_tip:
                base_dist = math.dist(ear_L_base, ear_R_base)
                tip_dist = math.dist(ear_L_tip, ear_R_tip)
                
                if base_dist > 5: # Avoid divide by zero
                    # Ratio < 1.0 means tips are closer than bases (Converging/Alert)
                    # Ratio > 1.2 means tips are wider than bases (Diverging/Neutral)
                    span_ratio = tip_dist / base_dist

        self.ear_angle_history.append(avg_angle)
        self.ear_symmetry_history.append(symmetry)
        self.ear_span_ratio_history.append(span_ratio)
        self.visibility_history.append(is_visible)

    def get_features(self):
        valid_angles = [a for a in self.ear_angle_history if a is not None]
        valid_sym = [s for s in self.ear_symmetry_history if s is not None]
        valid_span = [r for r in self.ear_span_ratio_history if r is not None]
        
        mean_angle = 0.0
        std_angle = 0.0
        mean_symmetry = 0.0
        mean_span = 1.2 # Default to "Relaxed/Wide"
        
        if valid_angles:
            mean_angle = np.mean(valid_angles)
            std_angle = np.std(valid_angles)
            
        if valid_sym:
            mean_symmetry = np.mean(valid_sym)
            
        if valid_span:
            mean_span = np.mean(valid_span)

        return {
            "ear_angle_mean": mean_angle,
            "ear_angle_std": std_angle,     
            "ear_symmetry_mean": mean_symmetry,
            "ear_span_ratio": mean_span,     # < 1.0 = Pricked/Converging
            "ear_visibility_score": len(valid_angles) / self.history_length
        }