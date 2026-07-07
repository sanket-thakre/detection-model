"""
Triple Riding Detection — Strict 3-Stage Pipeline
===================================================
Stage 1 : Detect motorcycles in the full frame
Stage 2 : For each motorcycle ROI, detect persons
Stage 3 : Run pose estimation on confirmed persons → count seated riders

If the rider count >= 3 a red violation banner is shown.
"""

import cv2
import numpy as np
from ultralytics import YOLO

# ── Models ────────────────────────────────────────────────────────────────────
det_model  = YOLO("yolov8n.pt")        # object detection  (COCO)
pose_model = YOLO("yolov8n-pose.pt")   # keypoint estimation

VIDEO_PATH = "C:\\Users\\thakr\\OneDrive\\Desktop\\yolo\\tripple_seat.mp4"

# ── COCO class IDs ────────────────────────────────────────────────────────────
BICYCLE_CLS    = 1
MOTORCYCLE_CLS = 3
PERSON_CLS     = 0

# ── COCO-17 keypoint indices ───────────────────────────────────────────────────
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP,      R_HIP      = 11, 12
L_KNEE,     R_KNEE     = 13, 14
L_ANKLE,    R_ANKLE    = 15, 16

# ── Tunable thresholds ────────────────────────────────────────────────────────
MOTO_CONF        = 0.30   # minimum confidence to accept a motorcycle detection
PERSON_CONF_DET  = 0.35   # minimum confidence to accept a person detection
KP_CONF          = 0.20   # minimum keypoint confidence
ROI_PAD_FRAC     = 0.35   # expand motorcycle box by this fraction for person search

# Rider posture thresholds
SEAT_TOP_FRAC    = 0.05   # seat zone: top 5 % of bike height
SEAT_BOT_FRAC    = 0.95   # seat zone: bottom 95 % of bike height
ANKLE_MARGIN     = 0.20   # ankles may be this far below the bike box
KNEE_HIP_MAX     = 0.80   # knee-hip drop / bike height limit (seated posture)


# ── Stage helpers ─────────────────────────────────────────────────────────────

def detect_motorcycles(frame, model):
    """
    Stage 1 — Return list of (x1,y1,x2,y2) for every motorcycle/bicycle
    detected in the full frame.  All other COCO classes are ignored.
    """
    result = model(frame, verbose=False)[0]
    bikes = []
    for box in result.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls in (BICYCLE_CLS, MOTORCYCLE_CLS) and conf >= MOTO_CONF:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bikes.append((int(x1), int(y1), int(x2), int(y2)))
    return bikes


def expand_roi(bbox, frame_shape, pad_frac=ROI_PAD_FRAC):
    """
    Expand a bounding box by pad_frac on each side (clamped to frame).
    Returns (x1, y1, x2, y2) and the (dx, dy) offset for coordinate mapping.
    """
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * pad_frac)
    pad_y = int(bh * pad_frac)
    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(w, x2 + pad_x)
    ry2 = min(h, y2 + pad_y)
    return (rx1, ry1, rx2, ry2), (rx1, ry1)


def detect_persons_in_roi(frame, roi_bbox, model):
    """
    Stage 2 — Crop the ROI from the full frame, run detection, keep only
    PERSON class boxes, and return them in full-frame coordinates.
    """
    (rx1, ry1, rx2, ry2), (off_x, off_y) = expand_roi(roi_bbox, frame.shape)
    roi_crop = frame[ry1:ry2, rx1:rx2]
    if roi_crop.size == 0:
        return []

    result = model(roi_crop, verbose=False)[0]
    persons = []
    for box in result.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls == PERSON_CLS and conf >= PERSON_CONF_DET:
            cx1, cy1, cx2, cy2 = box.xyxy[0].cpu().numpy()
            # Map back to full-frame coordinates
            persons.append((
                int(cx1 + off_x), int(cy1 + off_y),
                int(cx2 + off_x), int(cy2 + off_y)
            ))
    return persons


def estimate_poses(frame, person_bboxes, model):
    """
    Stage 3a — For each detected person bbox, run pose estimation on a tight
    crop and return (keypoints_xy, keypoint_confs) in full-frame coordinates.
    """
    results = []
    for (px1, py1, px2, py2) in person_bboxes:
        crop = frame[py1:py2, px1:px2]
        if crop.size == 0:
            continue
        pose_res = model(crop, verbose=False)[0]
        if pose_res.keypoints is None:
            continue
        kps   = pose_res.keypoints.xy.cpu().numpy()    # (N, 17, 2)
        confs = pose_res.keypoints.conf.cpu().numpy()  # (N, 17)
        for kp_set, conf_set in zip(kps, confs):
            # Translate crop-local coords back to full frame
            kp_full = kp_set.copy()
            kp_full[:, 0] += px1
            kp_full[:, 1] += py1
            results.append((kp_full, conf_set))
    return results


def is_seated_rider(person_kps, person_conf, bike_bbox):
    """
    Stage 3b — Biomechanics filter.
    Returns True only if the person's posture is consistent with sitting
    on a motorcycle (not standing beside it).
    """
    x1, y1, x2, y2 = bike_bbox
    bike_h = max(y2 - y1, 1)

    # Collect hip / knee / shoulder Y-values
    hip_y, knee_y, shoulder_y = [], [], []
    for idx in (L_HIP, R_HIP):
        if person_conf[idx] >= KP_CONF and person_kps[idx][0] > 0:
            hip_y.append(person_kps[idx][1])
    for idx in (L_KNEE, R_KNEE):
        if person_conf[idx] >= KP_CONF and person_kps[idx][0] > 0:
            knee_y.append(person_kps[idx][1])
    for idx in (L_SHOULDER, R_SHOULDER):
        if person_conf[idx] >= KP_CONF and person_kps[idx][0] > 0:
            shoulder_y.append(person_kps[idx][1])

    # No keypoints at all — can't confirm riding
    if not hip_y and not knee_y and not shoulder_y:
        return False

    # Test 1 — Body Y in seat zone
    body_y = hip_y if hip_y else shoulder_y
    if body_y:
        avg_y = sum(body_y) / len(body_y)
        if avg_y < (y1 - 0.20 * bike_h):
            return False   # clearly above bike
        if avg_y > (y2 + 0.20 * bike_h):
            return False   # clearly below bike

    # Test 2 — Ankles not touching ground
    ankle_limit = y2 + ANKLE_MARGIN * bike_h
    for idx in (L_ANKLE, R_ANKLE):
        if person_conf[idx] >= KP_CONF and person_kps[idx][0] > 0:
            if person_kps[idx][1] > ankle_limit:
                return False   # ankle on ground → standing

    # Test 3 — Knee-hip ratio (seated = knees not far below hips)
    if knee_y and hip_y:
        ratio = (sum(knee_y) / len(knee_y) - sum(hip_y) / len(hip_y)) / bike_h
        if ratio > KNEE_HIP_MAX:
            return False   # legs too straight → standing

    return True


# ── Visualisation helpers ─────────────────────────────────────────────────────

def draw_skeleton(frame, kps, confs, color=(0, 255, 255)):
    """Draw keypoint dots on the frame."""
    for i, (kp, cf) in enumerate(zip(kps, confs)):
        if cf >= KP_CONF and kp[0] > 0:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, color, -1)


def draw_violation_banner(frame, n_riders):
    banner_h = 60
    cv2.rectangle(frame, (0, 0), (frame.shape[1], banner_h), (0, 0, 200), -1)
    cv2.putText(
        frame,
        f"  TRIPLE RIDING VIOLATION  -  {n_riders} PERSONS ON BIKE",
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2
    )


# ── Main loop ─────────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()
    any_violation = False

    # ── STAGE 1 : Detect motorcycles ─────────────────────────────────────────
    motorcycles = detect_motorcycles(frame, det_model)

    # Fallback: if no motorcycle found treat entire frame as one zone
    if not motorcycles:
        h, w = frame.shape[:2]
        motorcycles = [(0, 0, w, h)]
        using_fallback = True
    else:
        using_fallback = False

    for bike_bbox in motorcycles:
        bx1, by1, bx2, by2 = bike_bbox

        # ── STAGE 2 : Detect persons inside expanded motorcycle ROI ──────────
        person_bboxes = detect_persons_in_roi(frame, bike_bbox, det_model)

        # ── STAGE 3 : Pose estimation on detected persons ────────────────────
        pose_data = estimate_poses(frame, person_bboxes, pose_model)

        # Count seated riders
        riders = 0
        for kps, confs in pose_data:
            if is_seated_rider(kps, confs, bike_bbox):
                riders += 1
                draw_skeleton(display, kps, confs, color=(0, 255, 255))

        # ── Draw person boxes ─────────────────────────────────────────────────
        for (px1, py1, px2, py2) in person_bboxes:
            cv2.rectangle(display, (px1, py1), (px2, py2), (255, 165, 0), 2)

        # ── Draw motorcycle box ───────────────────────────────────────────────
        violation = riders >= 3
        if violation:
            any_violation = True

        bike_color = (0, 0, 255) if violation else (0, 200, 0)
        if not using_fallback:
            cv2.rectangle(display, (bx1, by1), (bx2, by2), bike_color, 3)

        # Rider count label near the bike
        label = f"TRIPLE RIDING! ({riders})" if violation else f"Riders: {riders}"
        label_y = max(by1 - 12, 20)
        cv2.putText(display, label, (bx1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, bike_color, 2)

    # ── Global violation banner ───────────────────────────────────────────────
    if any_violation:
        draw_violation_banner(display, riders)

    cv2.imshow("Triple Riding Detection", display)
    if cv2.waitKey(1) & 0xFF == 27:   # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()