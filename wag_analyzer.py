import collections
import numpy as np
import math
import time
from pose_utils import get_keypoint, normalize_to_dog_body, get_virtual_spine_ref

class WagSequenceAnalyzer:
    """
    Analyzes pose sequences using Kinematic Decomposition + Limb Energy.
    Includes feature extraction for Machine Learning.
    """

    def __init__(self, history_length=30, fps=30):
        self.history_length = history_length
        self.fps = max(1, fps)
        
        # --- Histories ---
        self.tail_lateral_history = collections.deque(maxlen=self.history_length)
        self.tail_vertical_history = collections.deque(maxlen=self.history_length)
        self.spine_angle_history = collections.deque(maxlen=self.history_length)
        self.base_y_history = collections.deque(maxlen=self.history_length)
        self.tail_start_history = collections.deque(maxlen=self.history_length)
        self.paw_history = collections.deque(maxlen=self.history_length)
        self.spine_len_history = collections.deque(maxlen=self.history_length)

        # --- Frequency Thresholds ---
        self.WAG_FREQ_MIN_HZ = 2.0
        
        self.SMOOTHING_WINDOW = 5
        self.MIN_VALID_KP_PERCENT = 0.2

    def update(self, detections_in_frame):
        keypoints = None
        tail_start_kp = None
        lateral_offset = None
        vertical_offset = None 
        spine_angle = None
        base_y = None
        spine_len = None

        if (isinstance(detections_in_frame, list) and detections_in_frame and
            isinstance(detections_in_frame[0], dict) and 'keypoints' in detections_in_frame[0]):
            keypoints = detections_in_frame[0]['keypoints']
            tail_start_kp = get_keypoint(keypoints, "tail_start")
            
            # 1. Calculate Spine Length
            spine_ref = get_virtual_spine_ref(keypoints)
            if tail_start_kp and spine_ref:
                spine_len = math.dist(tail_start_kp, spine_ref)
                
                # 2. Spine Angle & Base Y
                dx = spine_ref[0] - tail_start_kp[0]
                dy = spine_ref[1] - tail_start_kp[1]
                spine_angle = math.degrees(math.atan2(dy, dx))
                base_y = tail_start_kp[1]

            # 3. Tail Vectors (Normalized)
            lat_raw, long_raw = normalize_to_dog_body(keypoints)
            
            if lat_raw is not None and spine_len and spine_len > 0:
                lateral_offset = lat_raw / spine_len 
                vertical_offset = long_raw / spine_len 
            
        self.tail_lateral_history.append(lateral_offset)
        self.tail_vertical_history.append(vertical_offset) 
        self.spine_angle_history.append(spine_angle)
        self.base_y_history.append(base_y)
        self.tail_start_history.append(tail_start_kp)
        self.paw_history.append(keypoints)
        self.spine_len_history.append(spine_len)

    def _get_avg_scale(self):
        valid = [s for s in self.spine_len_history if s is not None and s > 1.0]
        if not valid: return 1.0 
        return np.mean(valid)

    def _get_smoothed_1d(self, history):
        smoothed = []
        history_list = list(history)
        for i in range(len(history_list)):
            val = history_list[i]
            if val is None:
                smoothed.append(None); continue
            window_start = max(0, i - self.SMOOTHING_WINDOW + 1)
            window = [v for v in history_list[window_start : i + 1] if v is not None]
            smoothed.append(np.mean(window) if window else None)
        return smoothed

    def _run_fft_1d(self, history_1d, normalize_by_scale=False):
        smoothed = self._get_smoothed_1d(history_1d)
        valid = [v for v in smoothed if v is not None]
        min_req = int(self.history_length * self.MIN_VALID_KP_PERCENT)
        if len(valid) < min_req: return 0.0, 0.0
        
        try:
            y = np.array([v if v is not None else np.nan for v in smoothed])
            x = np.arange(self.history_length)
            mask = ~np.isnan(y)
            if np.sum(mask) < 2: return 0.0, 0.0
            interp = np.interp(x, x[mask], y[mask])
        except: return 0.0, 0.0

        if normalize_by_scale:
            scale = self._get_avg_scale()
            interp = interp / scale

        norm = interp - np.mean(interp)
        fft_pwr = np.abs(np.fft.fft(norm))**2
        fft_freq = np.fft.fftfreq(len(norm), d=1.0/self.fps)
        
        indices = np.where((fft_freq >= self.WAG_FREQ_MIN_HZ) & (fft_freq <= 12.0))[0]
        if len(indices) == 0: return 0.0, 0.0
        
        mean_pwr = np.mean(fft_pwr[indices])
        peak_freq = fft_freq[indices[np.argmax(fft_pwr[indices])]]
        return mean_pwr, peak_freq

    def _get_limb_energy(self):
        scale = self._get_avg_scale()
        total_disp = 0.0
        count = 0
        paw_indices = [0, 3, 6, 9] 
        
        history = list(self.paw_history)
        if len(history) < 2: return 0.0
        
        for i in range(1, len(history)):
            prev_kps = history[i-1]
            curr_kps = history[i]
            if not prev_kps or not curr_kps: continue
            
            frame_disp = 0
            frame_count = 0
            
            for pid in paw_indices:
                try:
                    kp1 = prev_kps[pid]
                    kp2 = curr_kps[pid]
                    if kp1[2] > 0.35 and kp2[2] > 0.35: 
                        dist = math.sqrt((kp1[0]-kp2[0])**2 + (kp1[1]-kp2[1])**2)
                        frame_disp += dist
                        frame_count += 1
                except: pass
            
            if frame_count > 0:
                norm_speed = (frame_disp / frame_count) / scale
                total_disp += norm_speed
                count += 1
                
        if count == 0: return 0.0
        return total_disp / count

    def get_features(self):
        """
        Returns a dictionary of raw numerical features for ML training.
        """
        tail_lat_pwr, tail_lat_freq = self._run_fft_1d(self.tail_lateral_history, normalize_by_scale=False)
        tail_vert_pwr, _ = self._run_fft_1d(self.tail_vertical_history, normalize_by_scale=False)
        spine_pwr, spine_freq = self._run_fft_1d(self.spine_angle_history, normalize_by_scale=False)
        bounce_pwr, _ = self._run_fft_1d(self.base_y_history, normalize_by_scale=True)
        limb_energy = self._get_limb_energy()

        return {
            "tail_lateral_power": tail_lat_pwr,
            "tail_lateral_freq": tail_lat_freq,
            "tail_vertical_power": tail_vert_pwr,
            "spine_sway_power": spine_pwr,
            "limb_energy": limb_energy,
            "body_bounce_power": bounce_pwr
        }

    # Kept for backward compatibility if needed, but not used for CSV generation
    def analyze_sequence(self):
        features = self.get_features()
        # Simple logic wrapper for legacy display...
        return "Legacy Mode", "Use get_features() for ML", str(features)