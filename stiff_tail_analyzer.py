import collections
import numpy as np
import math
from pose_utils import get_keypoint, get_virtual_spine_ref

class StiffTailSequenceAnalyzer:
    """ 
    Analyzes pose sequences for High/Stiff tail behavior.
    Includes feature extraction for Machine Learning.
    """
    def __init__(self, history_length=30, fps=30):
        self.history_length = history_length
        self.fps = max(1, fps)
        
        # --- History Buffers ---
        self.relative_angle_history = collections.deque(maxlen=self.history_length)
        self.tail_height_history = collections.deque(maxlen=self.history_length) # NEW: Tracks Up/Down
        self.tail_visible_history = collections.deque(maxlen=self.history_length)
        
        self.MIN_VALID_KP_PERCENT = 0.25

    def update(self, detections_in_frame):
        """ Calculate relative angle for the current frame and update history. """
        relative_angle = None
        tail_height_score = None # NEW
        is_visible = False

        if (isinstance(detections_in_frame, list) and detections_in_frame and
            isinstance(detections_in_frame[0], dict) and 'keypoints' in detections_in_frame[0]):
            
            keypoints = detections_in_frame[0]['keypoints']
            tail_base = get_keypoint(keypoints, "tail_start")
            tail_end = get_keypoint(keypoints, "tail_end")
            spine_ref = get_virtual_spine_ref(keypoints)

            if tail_base and tail_end and spine_ref:
                # 1. Existing Angle Logic (Magnitude only)
                vec_spine = (spine_ref[0] - tail_base[0], spine_ref[1] - tail_base[1])
                vec_tail = (tail_end[0] - tail_base[0], tail_end[1] - tail_base[1])
                angle_spine = math.degrees(math.atan2(vec_spine[1], vec_spine[0]))
                angle_tail = math.degrees(math.atan2(vec_tail[1], vec_tail[0]))
                
                diff = abs(angle_spine - angle_tail)
                if diff > 180: diff = 360 - diff
                relative_angle = diff
                
                # 2. NEW: Vertical Direction Logic
                # Calculate simple normalized height difference
                # Y increases downwards in images.
                # (TailEnd_Y - TailBase_Y)
                # Negative result = Tail is HIGHER than base (UP)
                # Positive result = Tail is LOWER than base (DOWN)
                spine_len = math.dist(tail_base, spine_ref)
                if spine_len > 0:
                    raw_y_diff = tail_end[1] - tail_base[1]
                    tail_height_score = raw_y_diff / spine_len

                is_visible = True

        self.relative_angle_history.append(relative_angle)
        self.tail_height_history.append(tail_height_score)
        self.tail_visible_history.append(is_visible)

    def get_features(self):
        """
        Returns raw numerical features for ML training.
        """
        valid_angles = [a for a in self.relative_angle_history if a is not None]
        valid_heights = [h for h in self.tail_height_history if h is not None]
        
        if len(valid_angles) < (self.history_length * self.MIN_VALID_KP_PERCENT):
            return {
                "tail_spine_angle_mean": -1.0, 
                "tail_spine_angle_std": -1.0,
                "tail_tip_height_mean": 0.0, # Default to neutral
                "tail_visibility_score": 0.0
            }

        return {
            "tail_spine_angle_mean": np.mean(valid_angles),
            "tail_spine_angle_std": np.std(valid_angles),
            "tail_tip_height_mean": np.mean(valid_heights), # < 0 means High, > 0 means Low
            "tail_visibility_score": len(valid_angles) / self.history_length
        }

    def analyze_sequence(self):
        return "Legacy Mode", "Use get_features()", ""