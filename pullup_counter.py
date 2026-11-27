"""
Real-time pull-up counter (webcam or video file).

- Detects motion in the image (frame differencing).
- Detects the person and draws red markers on the nose, shoulders, elbows, wrists, hips, knees and ankles.
- Counts pull-ups and shows whether the person is currently doing pull-ups.
- Shows "No person detected" when nobody is in the frame.

Requirements:
    pip install -r requirements.txt

Usage:
    python pullup_counter.py                    # webcam 0
    python pullup_counter.py --camera 1         # another webcam
    python pullup_counter.py --video workout.mp4

Keys: Q / ESC = quit, R = reset counter.
"""

import argparse
import math
import os
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = "pose_landmarker_lite.task"

# MediaPipe Pose landmark indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# Keypoints that get a red marker
PIN_POINTS = {
    NOSE: "Nose",
    L_SHOULDER: "L Shoulder", R_SHOULDER: "R Shoulder",
    L_ELBOW: "L Elbow", R_ELBOW: "R Elbow",
    L_WRIST: "L Wrist", R_WRIST: "R Wrist",
    L_HIP: "L Hip", R_HIP: "R Hip",
    L_KNEE: "L Knee", R_KNEE: "R Knee",
    L_ANKLE: "L Ankle", R_ANKLE: "R Ankle",
}

# Skeleton connections (thin lines between markers)
SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
]

VIS_MIN = 0.5           # minimum landmark visibility
RED = (0, 0, 255)       # BGR
WHITE = (255, 255, 255)
GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def ensure_model(path: str = MODEL_PATH) -> str:
    """Download the pose model on first run."""
    if not os.path.exists(path):
        print(f"Downloading pose model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
        print("Model downloaded.")
    return path


def angle(a, b, c) -> float:
    """Angle (degrees) at point b formed by a-b-c."""
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    norm = math.hypot(*ab) * math.hypot(*cb)
    if norm == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / norm))))


# --------------------------------------------------------------------------- #
# Motion detection (independent of the person)
# --------------------------------------------------------------------------- #
class MotionDetector:
    """Compares the current frame with the previous one; True if something moved."""

    def __init__(self, pixel_thresh: int = 25, area_ratio: float = 0.01):
        self.prev = None
        self.pixel_thresh = pixel_thresh
        self.area_ratio = area_ratio  # minimum share of the image that must change

    def update(self, frame_bgr) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        if self.prev is None:
            self.prev = gray
            return False
        diff = cv2.absdiff(self.prev, gray)
        self.prev = gray
        _, mask = cv2.threshold(diff, self.pixel_thresh, 255, cv2.THRESH_BINARY)
        changed = cv2.countNonZero(mask) / mask.size
        return changed > self.area_ratio


# --------------------------------------------------------------------------- #
# Pull-up logic
# --------------------------------------------------------------------------- #
class PullUpCounter:
    """
    Simple state machine:
      - "down": arms extended (elbow angle > DOWN_ANGLE)
      - "up":   nose at/above the wrist line OR elbow strongly bent
    One rep is counted on every down -> up transition.

    "Doing pull-ups" = person hanging (wrists above shoulders) AND
    vertical shoulder movement or a recent rep.
    """

    DOWN_ANGLE = 150      # degrees: arms almost straight
    UP_ANGLE = 70         # degrees: elbows well bent
    ACTIVE_WINDOW = 3.0   # seconds since the last rep to stay "active"
    MOTION_THRESH = 0.03  # vertical shoulder range (fraction of frame height)

    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.stage = None
        self.last_rep_time = 0.0
        self.elbow_angle = None
        self.shoulder_hist = deque(maxlen=30)  # ~1 s at 30 fps

    def update(self, pts: dict, now: float) -> dict:
        """
        pts: {landmark_index: (x, y)} normalised (0-1), visible points only.
        Returns a dict with the current state.
        """
        needed = [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]
        if not all(k in pts for k in needed):
            self.shoulder_hist.clear()
            return self._state(hanging=False, active=False)

        # Mean elbow angle, smoothed (EMA) to reduce jitter
        ang = (angle(pts[L_SHOULDER], pts[L_ELBOW], pts[L_WRIST])
               + angle(pts[R_SHOULDER], pts[R_ELBOW], pts[R_WRIST])) / 2
        self.elbow_angle = ang if self.elbow_angle is None else 0.6 * self.elbow_angle + 0.4 * ang

        shoulder_y = (pts[L_SHOULDER][1] + pts[R_SHOULDER][1]) / 2
        wrist_y = (pts[L_WRIST][1] + pts[R_WRIST][1]) / 2
        self.shoulder_hist.append(shoulder_y)

        # Image coordinates: smaller y = higher up
        hanging = wrist_y < shoulder_y - 0.05

        chin_over_bar = NOSE in pts and pts[NOSE][1] < wrist_y + 0.02
        is_up = chin_over_bar or self.elbow_angle < self.UP_ANGLE
        is_down = self.elbow_angle > self.DOWN_ANGLE

        if hanging:
            if is_down:
                self.stage = "down"
            elif is_up and self.stage == "down":
                self.stage = "up"
                self.count += 1
                self.last_rep_time = now
        else:
            self.stage = None

        moving = (len(self.shoulder_hist) >= 5
                  and max(self.shoulder_hist) - min(self.shoulder_hist) > self.MOTION_THRESH)
        recent_rep = (now - self.last_rep_time) < self.ACTIVE_WINDOW
        active = hanging and (moving or recent_rep)
        return self._state(hanging=hanging, active=active)

    def _state(self, hanging: bool, active: bool) -> dict:
        return {
            "count": self.count,
            "stage": self.stage,
            "elbow_angle": self.elbow_angle,
            "hanging": hanging,
            "active": active,
        }


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_pin(img, x: int, y: int):
    """Red map-pin style marker."""
    cv2.line(img, (x, y), (x, y - 14), (0, 0, 150), 2)
    cv2.circle(img, (x, y - 18), 8, RED, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y - 18), 8, WHITE, 1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 3, RED, -1, cv2.LINE_AA)


def draw_person(img, pts_px: dict, show_labels: bool):
    for a, b in SKELETON:
        if a in pts_px and b in pts_px:
            cv2.line(img, pts_px[a], pts_px[b], WHITE, 2, cv2.LINE_AA)
    for idx, (x, y) in pts_px.items():
        if idx in PIN_POINTS:
            draw_pin(img, x, y)
            if show_labels:
                cv2.putText(img, PIN_POINTS[idx], (x + 10, y - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)


def draw_panel(img, lines):
    """Semi-transparent panel in the top-left corner."""
    h = 30 * len(lines) + 15
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (360, 10 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (20, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2, cv2.LINE_AA)


def draw_centered(img, text, color, scale=1.4):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    h, w = img.shape[:2]
    org = ((w - tw) // 2, (h + th) // 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Real-time pull-up counter")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--video", type=str, default=None, help="path to a video file")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="pose model (.task)")
    parser.add_argument("--labels", action="store_true", help="show keypoint names next to the markers")
    args = parser.parse_args()

    # Imported here so the rest of the module can be tested without MediaPipe
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video.")

    motion = MotionDetector()
    counter = PullUpCounter()
    start = time.time()
    last_ts = -1
    prev_t = time.time()
    fps = 0.0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.video:
                frame = cv2.flip(frame, 1)  # mirror the webcam image

            h, w = frame.shape[:2]
            now = time.time()

            # VIDEO mode requires strictly increasing timestamps (ms)
            ts = int((now - start) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts)

            movement = motion.update(frame)

            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            if not result.pose_landmarks:
                counter.update({}, now)
                draw_centered(frame, "No person detected", RED)
                draw_panel(frame, [
                    (f"Pull-ups: {counter.count}", WHITE),
                    (f"Movement: {'YES' if movement else 'NO'}", YELLOW if movement else WHITE),
                    (f"FPS: {fps:.0f}", WHITE),
                ])
            else:
                lms = result.pose_landmarks[0]
                pts_norm, pts_px = {}, {}
                for idx, lm in enumerate(lms):
                    if (lm.visibility or 0) >= VIS_MIN:
                        pts_norm[idx] = (lm.x, lm.y)
                        pts_px[idx] = (int(lm.x * w), int(lm.y * h))

                state = counter.update(pts_norm, now)
                draw_person(frame, pts_px, args.labels)

                status = "Doing pull-ups" if state["active"] else "Not doing pull-ups"
                ang = state["elbow_angle"]
                draw_panel(frame, [
                    (f"Pull-ups: {state['count']}", WHITE),
                    (f"Status: {status}", GREEN if state["active"] else RED),
                    (f"Stage: {state['stage'] or '-'}", WHITE),
                    (f"Elbow angle: {ang:.0f}" if ang is not None else "Elbow angle: -", WHITE),
                    (f"Movement: {'YES' if movement else 'NO'}", YELLOW if movement else WHITE),
                    (f"FPS: {fps:.0f}", WHITE),
                ])

            cv2.imshow("Pull-up Counter", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                counter.reset()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
