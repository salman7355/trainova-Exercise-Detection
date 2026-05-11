import cv2
import mediapipe as mp
import numpy as np
from collections import deque

from src.ThreadedCamera import ThreadedCamera
from src.exercises.Exercise import Exercise
from src.utils import rescale_frame

mp_drawing = mp.solutions.drawing_utils
mp_pose   = mp.solutions.pose


def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(np.degrees(radians))
    return 360 - angle if angle > 180 else angle

def smooth(buf, val):
    buf.append(val)
    return np.mean(buf)

def draw_feedback(image, feedback_list, start_y=170):
    for i, (msg, color) in enumerate(feedback_list):
        y = start_y + i * 42
        (w, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(image, (44, y-22), (54+w, y+8), (0,0,0), -1)
        cv2.putText(image, msg, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

def draw_camera_tip(image, tip):
    h, w = image.shape[:2]
    (tw, _), _ = cv2.getTextSize(tip, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(image, (0, h-30), (tw+12, h), (0,0,0), -1)
    cv2.putText(image, tip, (6, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,220,255), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# FEEDBACK ENGINE  — Shoulder Taps
# ─────────────────────────────────────────────
# Camera: TOP-DOWN or FRONT view works best.
# For standard webcam (front/slight angle): detect wrist rising to shoulder height.
#
# Detection strategy:
#   A tap is counted when a wrist landmark rises ABOVE the shoulder landmark (y-axis).
#   MediaPipe y increases downward, so wrist.y < shoulder.y means hand is raised.
#
# Body stability is checked via hip sway:
#   hip_diff = |left_hip.x - right_hip.x| changes when hips rotate — flag if large change

def get_feedback(body_line_angle, hip_sway, wrist_raised, side):
    feedback = []

    # ── BODY STABILITY ───────────────────────────────────────────────────
    if hip_sway > 0.06:   # normalised x-coordinate shift
        feedback.append(("Keep hips still — don't rotate",          (0, 0, 255)))
    else:
        feedback.append(("Hips stable — good",                      (0, 200, 0)))

    # ── BODY LINE (plank position) ────────────────────────────────────────
    if body_line_angle < 155:
        feedback.append(("Hips sagging — brace your core",          (0, 0, 255)))
    elif body_line_angle > 200:
        feedback.append(("Hips too high",                            (0, 165, 255)))
    else:
        feedback.append(("Body line straight",                       (0, 200, 0)))

    # ── TAP PROMPT ────────────────────────────────────────────────────────
    if wrist_raised:
        feedback.append((f"{side} hand tapped!",                     (0, 255, 100)))

    return feedback


CAMERA_TIP = "Camera tip: FRONT view or slight angle, 1-1.5m away"

class ShoulderTap(Exercise):

    def __init__(self):
        self.scount       = 0           # total taps (both sides)
        self.left_taps    = 0
        self.right_taps   = 0

        self._bbuf        = deque(maxlen=6)
        self._hip_x_buf   = deque(maxlen=6)

        # debounce per side
        self._ldebounce   = 0
        self._rdebounce   = 0
        self._DEBOUNCE_N  = 20

        # baseline hip distance (set on first frame)
        self._hip_baseline = None

    def exercise(self, source):
        pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        cam  = ThreadedCamera(source)

        while True:
            success, image = cam.show_frame()
            if not success or image is None:
                continue

            image        = cv2.flip(image, 1)
            h_img, w_img = image.shape[:2]
            rgb          = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results      = pose.process(rgb)
            image        = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            lm       = results.pose_landmarks.landmark if results.pose_landmarks else []
            feedback = []

            if self._ldebounce > 0: self._ldebounce -= 1
            if self._rdebounce > 0: self._rdebounce -= 1

            wrist_raised = False
            tap_side     = ""

            try:
                l_shoulder = lm[11]; r_shoulder = lm[12]
                l_wrist    = lm[15]; r_wrist    = lm[16]
                l_hip      = lm[23]; r_hip      = lm[24]
                l_ankle    = lm[27]; r_ankle    = lm[28]

                # Body-line: use average shoulder/hip/ankle
                class AvgLM:
                    def __init__(self, x, y): self.x=x; self.y=y
                avg_shoulder = AvgLM((l_shoulder.x+r_shoulder.x)/2, (l_shoulder.y+r_shoulder.y)/2)
                avg_hip      = AvgLM((l_hip.x+r_hip.x)/2,           (l_hip.y+r_hip.y)/2)
                avg_ankle    = AvgLM((l_ankle.x+r_ankle.x)/2,       (l_ankle.y+r_ankle.y)/2)

                raw_body   = calculate_angle(avg_shoulder, avg_hip, avg_ankle)
                body_angle = smooth(self._bbuf, raw_body)

                # Hip sway: difference in hip x from baseline
                hip_mid = (l_hip.x + r_hip.x) / 2
                if self._hip_baseline is None:
                    self._hip_baseline = hip_mid
                hip_sway = abs(hip_mid - self._hip_baseline)

                # ── Tap detection ─────────────────────────────────────────
                # LEFT wrist taps RIGHT shoulder: left wrist.x > right shoulder.x
                # and wrist is near shoulder height (y diff < 0.1)
                left_tap  = (l_wrist.x > r_shoulder.x - 0.05 and
                             abs(l_wrist.y - r_shoulder.y) < 0.12 and
                             self._ldebounce == 0)

                right_tap = (r_wrist.x < l_shoulder.x + 0.05 and
                             abs(r_wrist.y - l_shoulder.y) < 0.12 and
                             self._rdebounce == 0)

                if left_tap:
                    self.left_taps   += 1
                    self.scount      += 1
                    self._ldebounce   = self._DEBOUNCE_N
                    wrist_raised, tap_side = True, "LEFT"

                if right_tap:
                    self.right_taps  += 1
                    self.scount      += 1
                    self._rdebounce   = self._DEBOUNCE_N
                    wrist_raised, tap_side = True, "RIGHT"

                feedback = get_feedback(body_angle, hip_sway, wrist_raised, tap_side)

                # Angle badge
                cv2.putText(image, f"Body: {int(body_angle)} deg",
                            (w_img-200, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200,200,200), 2, cv2.LINE_AA)

            except (IndexError, AttributeError):
                feedback = [("Get into frame — front view needed", (0,220,255))]

            # ── Counters ──────────────────────────────────────────────────
            cv2.putText(image, f"Taps: {self.scount}",
                        (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,255,0), 3, cv2.LINE_AA)
            cv2.putText(image, f"L:{self.left_taps}  R:{self.right_taps}",
                        (50,105), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200,200,0), 2, cv2.LINE_AA)

            draw_feedback(image, feedback, start_y=155)
            draw_camera_tip(image, CAMERA_TIP)

            cv2.imshow("GymLytics — Shoulder Taps", rescale_frame(image, 100))
            if cv2.waitKey(1) & 0xFF == 27:
                break

        pose.close()