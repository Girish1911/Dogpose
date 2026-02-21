import collections
import numpy as np
import math

# ==========================================
# IMPORTANT: PUT YOUR 5 NUMBERS HERE!
# ==========================================
IDX_NOSE = 32        # Replace with your actual nose index
IDX_L_BASE = 11      # Replace with your actual left ear base index
IDX_L_TIP = 5       # Replace with your actual left ear tip index
IDX_R_BASE = 12      # Replace with your actual right ear base index
IDX_R_TIP = 2       # Replace with your actual right ear tip index

class EarSequenceAnalyzer:
    def __init__(self, history_length=30, fps=30):
        self.history_length = history_length
        
        # --- History Buffers ---
        self.ear_angle_history = collections.deque(maxlen=self.history_length)
        self.ear_symmetry_history = collections.deque(maxlen=self.history_length)
        self.ear_span_ratio_history = collections.deque(maxlen=self.history_length)
        self.visibility_history = collections.deque(maxlen=self.history_length)

    def _calculate_angle(self, base, tip, nose):
        vec_ref = np.array([nose[0] - base[0], nose[1] - base[1]])
        vec_ear = np.array([tip[0] - base[0], tip[1] - base[1]])
        
        norm_ref = np.linalg.norm(vec_ref)
        norm_ear = np.linalg.norm(vec_ear)
        
        if norm_ref < 1e-6 or norm_ear < 1e-6: return None
            
        dot_product = np.dot(vec_ref, vec_ear)
        cos_angle = dot_product / (norm_ref * norm_ear)
        angle_rad = math.acos(np.clip(cos_angle, -1.0, 1.0))
        return math.degrees(angle_rad)

    def update(self, landmarks):
        """
        Takes the raw list of 46 (x,y) tuples from DogLandmarkNet.
        """
        avg_angle = None
        symmetry = None 
        span_ratio = None
        is_visible = False

        if landmarks and len(landmarks) == 46:
            # Extract points using hardcoded indices
            nose = landmarks[IDX_NOSE]
            ear_L_base = landmarks[IDX_L_BASE]
            ear_R_base = landmarks[IDX_R_BASE]
            ear_L_tip = landmarks[IDX_L_TIP]
            ear_R_tip = landmarks[IDX_R_TIP]
            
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
            if ear_L_base and ear_R_base and ear_L_tip and ear_R_tip:
                base_dist = math.dist(ear_L_base, ear_R_base)
                tip_dist = math.dist(ear_L_tip, ear_R_tip)
                
                if base_dist > 5: 
                    span_ratio = tip_dist / base_dist

        self.ear_angle_history.append(avg_angle)
        self.ear_symmetry_history.append(symmetry)
        self.ear_span_ratio_history.append(span_ratio)
        self.visibility_history.append(is_visible)

    def get_features(self):
        valid_angles = [a for a in self.ear_angle_history if a is not None]
        valid_sym = [s for s in self.ear_symmetry_history if s is not None]
        valid_span = [r for r in self.ear_span_ratio_history if r is not None]
        
        mean_angle = np.mean(valid_angles) if valid_angles else 0.0
        std_angle = np.std(valid_angles) if valid_angles else 0.0
        mean_symmetry = np.mean(valid_sym) if valid_sym else 0.0
        mean_span = np.mean(valid_span) if valid_span else 1.2 # Default Relaxed
        
        return {
            "ear_angle_mean": mean_angle,
            "ear_angle_std": std_angle,     
            "ear_symmetry_mean": mean_symmetry,
            "ear_span_ratio": mean_span,     
            "ear_visibility_score": len(valid_angles) / self.history_length
        }