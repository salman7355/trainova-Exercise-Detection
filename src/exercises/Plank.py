import cv2
import mediapipe as mp
import numpy as np
import time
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

def draw_angle_badge(image, label, value, pos, color=(200,200,200)):
    cv2.putText(image, f"{label}: {int(value)} deg", pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

def draw_camera_tip(image, tip):
    h, w = image.shape[:2]
    (tw, _), _ = cv2.getTextSize(tip, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(image, (0, h-30), (tw+12, h), (0,0,0), -1)
    cv2.putText(image, tip, (6, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,220,255), 1, cv2.LINE_AA)

def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


# ─────────────────────────────────────────────
# FEEDBACK ENGINE  — Plank
# ─────────────────────────────────────────────
# Camera: SIDE view, full body visible
# Plank has NO reps — it's a HOLD timer.
# Key angles:
#   body_line  = shoulder → hip → ankle  (target 165-185°, perfectly flat)
#   shoulder   = elbow → shoulder → hip  (elbows under shoulders)

HOLD_THRESHOLD = 5   # seconds of good form before timer starts counting

def get_feedback(body_angle, shoulder_angle):
    feedback  = []
    form_good = True

    # ── BODY LINE ────────────────────────────────────────────────────────
    if body_angle < 155:
        feedback.append(("Hips sagging — squeeze core & glutes", (0, 0, 255)))
        form_good = False
    elif body_angle > 200:
        feedback.append(("Hips too high — lower them",            (0, 165, 255)))
        form_good = False
    else:
        feedback.append(("Body line straight — hold it!",         (0, 200, 0)))

    # ── SHOULDER STACK ───────────────────────────────────────────────────
    if shoulder_angle < 70:
        feedback.append(("Move elbows under shoulders",            (0, 165, 255)))
        form_good = False
    elif shoulder_angle > 110:
        feedback.append(("Elbows too far back — shift forward",    (0, 165, 255)))
        form_good = False
    else:
        feedback.append(("Shoulders stacked — good",               (0, 200, 0)))

    return feedback, form_good


CAMERA_TIP = "Camera tip: SIDE view, floor level, 1.5-2m away"

class Plank(Exercise):

    def __init__(self):
        self._bbuf        = deque(maxlen=8)   # body angle
        self._sbuf        = deque(maxlen=8)   # shoulder angle
        self._hold_start  = None              # when good form started
        self._total_hold  = 0.0              # accumulated good-form seconds
        self._in_plank    = False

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
            form_good = False

            try:
                use_left = lm[11].visibility >= lm[12].visibility

                if use_left:
                    shoulder, elbow, hip, ankle = lm[11], lm[13], lm[23], lm[27]
                else:
                    shoulder, elbow, hip, ankle = lm[12], lm[14], lm[24], lm[28]

                raw_body     = calculate_angle(shoulder, hip,      ankle)
                raw_shoulder = calculate_angle(elbow,    shoulder,  hip)

                body_angle     = smooth(self._bbuf, raw_body)
                shoulder_angle = smooth(self._sbuf, raw_shoulder)

                feedback, form_good = get_feedback(body_angle, shoulder_angle)

                draw_angle_badge(image, "Body ",     body_angle,     (w_img-210, 45))
                draw_angle_badge(image, "Shoulder",  shoulder_angle, (w_img-210, 75))

            except (IndexError, AttributeError):
                feedback  = [("Get into frame — full side view needed", (0,220,255))]
                form_good = False

            # ── Timer logic ───────────────────────────────────────────────
            now = time.time()
            if form_good:
                if self._hold_start is None:
                    self._hold_start = now
                current_hold = self._total_hold + (now - self._hold_start)
            else:
                if self._hold_start is not None:
                    self._total_hold += now - self._hold_start
                    self._hold_start  = None
                current_hold = self._total_hold

            # ── Timer display ─────────────────────────────────────────────
            timer_color = (0,255,0) if form_good else (0,0,255)
            cv2.putText(image, format_time(current_hold),
                        (50,65), cv2.FONT_HERSHEY_SIMPLEX,
                        2.0, timer_color, 4, cv2.LINE_AA)

            status_text  = "HOLDING" if form_good else "FIX FORM"
            status_color = (0,200,0) if form_good else (0,0,255)
            cv2.putText(image, status_text,
                        (50,110), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, status_color, 2, cv2.LINE_AA)

            draw_feedback(image, feedback, start_y=155)
            draw_camera_tip(image, CAMERA_TIP)

            cv2.imshow("GymLytics — Plank", rescale_frame(image, 100))
            if cv2.waitKey(1) & 0xFF == 27:
                break

        pose.close()