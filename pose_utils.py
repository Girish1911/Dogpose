import numpy as np
import math

# This dictionary maps the keypoint index to its name.
KEYPOINT_DICT = {
    0: "front_left_paw", 1: "front_left_knee", 2: "front_left_elbow",
    3: "rear_left_paw", 4: "rear_left_knee", 5: "rear_left_hip",
    6: "front_right_paw", 7: "front_right_knee", 8: "front_right_elbow",
    9: "rear_right_paw", 10: "rear_right_knee", 11: "rear_right_hip",
    12: "tail_start", 13: "tail_end", 14: "left_ear_base",
    15: "right_ear_base", 16: "nose", 17: "chin",
    18: "left_ear_tip", 19: "right_ear_tip", 20: "left_eye",
    21: "right_eye", 22: "withers", 23: "throat"
}

CONFIDENCE_THRESHOLD = 0.35

def get_keypoint(keypoints, name):
    """Safely retrieves a keypoint's (x, y) coordinates by name, checking confidence."""
    if not isinstance(keypoints, (list, tuple)) or not keypoints: return None
    try:
        index = list(KEYPOINT_DICT.keys())[list(KEYPOINT_DICT.values()).index(name)]
        if 0 <= index < len(keypoints):
            kp_data = keypoints[index]
            if isinstance(kp_data, (list, tuple)) and len(kp_data) == 3:
                x, y, conf = kp_data
                if conf > CONFIDENCE_THRESHOLD:
                    return (int(x), int(y))
    except (ValueError, IndexError, TypeError): pass
    return None

def get_vector(p1, p2):
    """Returns vector p2 - p1."""
    return (p2[0] - p1[0], p2[1] - p1[1])

def get_virtual_spine_ref(keypoints):
    """
    Calculates a stable reference point for the front of the dog.
    PRIORITY: Elbow Midpoint (Stable Torso) -> Ear Midpoint -> Nose.
    """
    # 1. Try Midpoint of Front Elbows (Kp 2 & 8)
    # This is the most stable point on the torso, unaffected by head turns.
    elb_l = get_keypoint(keypoints, "front_left_elbow")
    elb_r = get_keypoint(keypoints, "front_right_elbow")
    
    if elb_l and elb_r:
        mid_x = (elb_l[0] + elb_r[0]) / 2
        mid_y = (elb_l[1] + elb_r[1]) / 2
        
        # Adjustment: Elbows are lower than withers. 
        # We estimate the height of the leg (paw to elbow) to shift Y up.
        paw_l = get_keypoint(keypoints, "front_left_paw")
        offset = 30 # Default pixel offset
        if paw_l:
            leg_len = math.dist(elb_l, paw_l)
            offset = leg_len * 0.5 # Estimate withers are half a leg length above elbows
            
        # Shift Y up (negative Y) to approximate Withers
        return (mid_x, mid_y - offset)

    # 2. Fallback: Midpoint of Ear Bases (Okay, but affected by head tilt)
    le_base = get_keypoint(keypoints, "left_ear_base")
    re_base = get_keypoint(keypoints, "right_ear_base")
    if le_base and re_base:
        return ((le_base[0] + re_base[0]) / 2, (le_base[1] + re_base[1]) / 2)

    # 3. Fallback: Nose
    nose = get_keypoint(keypoints, "nose")
    if nose: return nose
        
    return None

def normalize_to_dog_body(keypoints):
    """
    Transforms the tail_end position into a local coordinate system.
    """
    tail_base = get_keypoint(keypoints, "tail_start")
    tail_end = get_keypoint(keypoints, "tail_end")
    spine_ref = get_virtual_spine_ref(keypoints)

    if not tail_base or not tail_end or not spine_ref:
        return None, None

    spine_vec = get_vector(tail_base, spine_ref)
    tail_vec = get_vector(tail_base, tail_end)

    spine_len = math.sqrt(spine_vec[0]**2 + spine_vec[1]**2)
    if spine_len < 1e-6: return None, None
    
    u_fwd = (spine_vec[0] / spine_len, spine_vec[1] / spine_len)
    u_right = (-u_fwd[1], u_fwd[0])
    
    lateral_offset = (tail_vec[0] * u_right[0]) + (tail_vec[1] * u_right[1])
    longitudinal_offset = (tail_vec[0] * u_fwd[0]) + (tail_vec[1] * u_fwd[1])
    
    return lateral_offset, longitudinal_offset

def get_tail_3d_orientation(keypoints):
    """Estimates foreshortening."""
    lat, longit = normalize_to_dog_body(keypoints)
    if lat is None: return "unknown"
    
    tail_base = get_keypoint(keypoints, "tail_start")
    spine_ref = get_virtual_spine_ref(keypoints)
    
    if not tail_base or not spine_ref: return "unknown"
    
    spine_len = math.dist(tail_base, spine_ref)
    tail_len_projected = math.sqrt(lat**2 + longit**2)
    
    if spine_len < 1: return "unknown"

    ratio = tail_len_projected / spine_len
    if ratio < 0.35: return "foreshortened"
    else: return "parallel"

def is_play_bow(keypoints):
    """Checks for play bow."""
    shoulders = get_virtual_spine_ref(keypoints) # Use our new stable ref
    tail_start = get_keypoint(keypoints, "tail_start")
    
    if shoulders and tail_start:
        if tail_start[1] < shoulders[1] - 30: 
            return True
    return False

def get_detailed_tail_position(keypoints):
    """Helper for Stiff Tail Analyzer."""
    lateral, _ = normalize_to_dog_body(keypoints)
    
    if lateral is None:
        return "unknown", "Could not determine tail position."
    
    side_desc = "Center"
    if lateral > 20: side_desc = "Right"
    elif lateral < -20: side_desc = "Left"
    
    vert_desc = "Neutral"
    tail_start = get_keypoint(keypoints, "tail_start")
    tail_end = get_keypoint(keypoints, "tail_end")
    if tail_start and tail_end:
         if tail_end[1] < tail_start[1] - 20: vert_desc = "high"
         elif tail_end[1] > tail_start[1] + 20: vert_desc = "low"

    return f"{vert_desc}-{side_desc}", f"Tail: {vert_desc} {side_desc}"

def analyze_static_pose(keypoints):
    """Static analysis."""
    if not keypoints: return "No dog detected", "Cannot perform analysis."
    if is_play_bow(keypoints): 
        return "Play Bow Detected!", "Invitation to play (Hips high, Front low)."
    
    pos_str, expl = get_detailed_tail_position(keypoints)
    z_orient = get_tail_3d_orientation(keypoints)
    
    if pos_str != "unknown":
        if "foreshortened" in z_orient: expl += " (Angled into camera)"
        return f"Static: {pos_str.replace('-', ' ').title()}", expl

    return "Neutral Pose", "Dog posture appears neutral."